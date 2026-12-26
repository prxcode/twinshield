from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from pydantic import Field

from twinshield.core.config import ProbeConfig, StrictModel
from twinshield.core.crops import box_slice
from twinshield.core.idf1 import idf1
from twinshield.core.interfaces import LeakageProbe, VideoSource
from twinshield.core.types import Metric
from twinshield.probes.osnet import OsnetProbe


@dataclass
class Track:
    camera: str
    person: int
    boxes: int = 0
    # ground position in metres for each frame
    places: dict[int, np.ndarray] = field(default_factory=dict)
    crops: list[np.ndarray] = field(default_factory=list)
    look: np.ndarray | None = None


@dataclass(frozen=True)
class Rule:
    """How the attacker joins tracks. Picked on the training part."""

    weight: float
    limit: float


class TrajectoryParams(StrictModel):
    crops_per_track: int = Field(default=5, ge=1)
    # random error added to each position, because dataset boxes are cleaner than a real detector
    position_error_m: float = Field(default=0.5, ge=0)


def pair_scores(tracks: list[Track]) -> tuple[np.ndarray, np.ndarray]:
    """Look similarity and ground distance of every pair. nan means never seen together."""
    looks = np.stack([t.look for t in tracks])
    distance = np.full((len(tracks), len(tracks)), np.nan)
    for i, a in enumerate(tracks):
        for j in range(i):
            times = a.places.keys() & tracks[j].places.keys()
            if times and a.camera != tracks[j].camera:
                gaps = [np.linalg.norm(a.places[t] - tracks[j].places[t]) for t in times]
                distance[i, j] = distance[j, i] = np.median(gaps)
    return looks @ looks.T, distance


def join_all(tracks: list[Track], score: np.ndarray, limits: np.ndarray) -> list[np.ndarray]:
    """Join the best pairs first and return the groups at each limit.

    A person can have only one track in each camera.
    """
    group = np.arange(len(tracks))
    members = {i: [i] for i in group}
    cameras = {i: {t.camera} for i, t in enumerate(tracks)}
    rows, cols = np.tril_indices(len(tracks), -1)
    values = score[rows, cols]
    order = np.argsort(-values, kind="stable")
    ends = np.searchsorted(-values[order], -np.asarray(limits), side="right")
    found: list[np.ndarray] = [group] * len(ends)
    done = 0
    # one pass is enough because a lower limit only adds more pairs at the end
    for k in np.argsort(ends, kind="stable"):
        for i, j in zip(rows[order[done : ends[k]]], cols[order[done : ends[k]]], strict=True):
            a, b = group[i], group[j]
            if a == b or cameras[a] & cameras[b]:
                continue
            for member in members[b]:
                group[member] = a
            members[a] += members.pop(b)
            cameras[a] |= cameras.pop(b)
        done = max(done, ends[k])
        found[k] = group.copy()
    return found


def join(tracks: list[Track], score: np.ndarray, limit: float) -> np.ndarray:
    return join_all(tracks, score, np.array([limit]))[0]


def quality(tracks: list[Track], group: np.ndarray) -> float:
    _, person = np.unique([t.person for t in tracks], return_inverse=True)
    _, group = np.unique(group, return_inverse=True)
    boxes = np.array([t.boxes for t in tracks])
    shared = np.zeros((group.max() + 1, person.max() + 1))
    np.add.at(shared, (group, person), boxes)
    return idf1(shared, boxes.sum(), boxes.sum())


class Trajectory(LeakageProbe):
    """Follows people through all cameras by where they stand and how they look."""

    modes = {
        "motion": (0.0,),
        "look": (np.inf,),
        "both": (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf),
    }

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        if cfg.attacker != "adaptive":
            raise ValueError(
                "trajectory needs attacker: adaptive, to pick its limits on training video"
            )
        self.params = TrajectoryParams(**cfg.params)
        self.embedder = OsnetProbe(ProbeConfig(name="osnet"), seed)
        self.rules: dict[tuple[str, str], Rule] = {}

    def tracks(self, source: VideoSource, to_ground: Callable) -> list[Track]:
        found: dict[tuple[str, int], Track] = {}
        rng = np.random.default_rng(self.seed)
        for camera in source.cameras:
            for clip in source.clips(camera):
                for frame_id, image, boxes in zip(
                    clip.frame_ids, clip.images, clip.boxes, strict=True
                ):
                    for box in boxes:
                        crop = image[box_slice(box, *image.shape[:2])]
                        if box.person_id is None or not crop.size:
                            continue
                        track = found.setdefault(
                            (camera, box.track_id), Track(camera, box.person_id)
                        )
                        track.boxes += 1
                        x1, _, x2, y2 = box.xyxy
                        place = to_ground(camera, np.array([(x1 + x2) / 2, y2]))
                        if place is not None:
                            error = rng.normal(0, self.params.position_error_m, 2)
                            track.places[frame_id] = place + error
                        track.crops.append(crop.copy())
                        # keep only the biggest crops, they show the most detail
                        track.crops.sort(key=len, reverse=True)
                        del track.crops[self.params.crops_per_track :]
        tracks = list(found.values())
        crops = [crop for t in tracks for crop in t.crops]
        size = self.embedder.batch_size
        looks = np.concatenate(
            [self.embedder.embed(crops[i : i + size]) for i in range(0, len(crops), size)]
        )
        for track, part in zip(
            tracks, np.split(looks, np.cumsum([len(t.crops) for t in tracks])[:-1]), strict=True
        ):
            mean = part.mean(axis=0)
            track.look = mean / np.linalg.norm(mean)
            track.crops = []
        return tracks

    def score(self, look: np.ndarray, distance: np.ndarray, weight: float) -> np.ndarray:
        if weight == np.inf:
            return look
        # pairs never seen at the same time can only be joined by looks
        gap = np.where(np.isnan(distance), 100.0, distance)
        return weight * look - gap

    def pick_rule(self, tracks: list[Track], mode: str) -> Rule:
        look, distance = pair_scores(tracks)
        best, best_quality = Rule(self.modes[mode][0], np.inf), -1.0
        lower = np.tril_indices(len(tracks), -1)
        for weight in self.modes[mode]:
            score = self.score(look, distance, weight)
            limits = np.unique(np.quantile(score[lower], np.linspace(0.8, 1, 60)))
            for limit, group in zip(limits, join_all(tracks, score, limits), strict=True):
                found = quality(tracks, group)
                if found > best_quality:
                    best, best_quality = Rule(weight, float(limit)), found
        return best

    def fit(self, raw: VideoSource, anon: VideoSource) -> None:
        for kind, source in (("raw", raw), ("anon", anon)):
            tracks = self.tracks(source, raw.to_ground)
            for mode in self.modes:
                self.rules[kind, mode] = self.pick_rule(tracks, mode)

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        if not self.rules:
            raise ValueError("call fit before evaluate")
        values = {}
        for kind, source in (("raw", raw), ("anon", anon)):
            tracks = self.tracks(source, raw.to_ground)
            look, distance = pair_scores(tracks)
            for mode in self.modes:
                rule = self.rules[kind, mode]
                group = join(tracks, self.score(look, distance, rule.weight), rule.limit)
                values[f"idf1_{mode}_{kind}"] = quality(tracks, group)
        values["idf1_no_attack"] = quality(tracks, np.arange(len(tracks)))
        people = len({t.person for t in tracks})
        floor, top = values["idf1_no_attack"], values["idf1_both_raw"]
        if top > floor:
            values = {"leakage": (values["idf1_both_anon"] - floor) / (top - floor), **values}
        return [
            Metric(
                name=f"{self.cfg.name}.{name}",
                status="ok",
                value=value,
                n=people,
                higher_is_better=False,
            )
            for name, value in values.items()
        ]

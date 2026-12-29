from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image
from pydantic import Field

from twinshield.core.config import ProbeConfig, StrictModel
from twinshield.core.crops import box_slice
from twinshield.core.interfaces import LeakageProbe, VideoSource
from twinshield.core.types import Metric


@dataclass
class Crops:
    features: np.ndarray
    people: np.ndarray
    cameras: np.ndarray


@dataclass
class Ranking:
    """One entry per query."""

    ap: np.ndarray
    rank1: np.ndarray
    chance: np.ndarray
    people: np.ndarray


def average_precision(hits: np.ndarray) -> np.ndarray:
    """One value per row. Each row needs at least one hit."""
    places = np.arange(1, hits.shape[1] + 1)
    return (np.cumsum(hits, axis=1) * hits / places).sum(axis=1) / hits.sum(axis=1)


def rank(query: Crops, gallery: Crops, seed: int) -> Ranking:
    """Search each query in the crops of all other cameras.

    Chance is the score of the same search done with crops of other people from the same camera.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for camera in np.unique(query.cameras):
        here = query.cameras == camera
        other = gallery.cameras != camera
        people, gallery_people = query.people[here], gallery.people[other]
        # rounding and random order stop ties from following the storage order
        scores = np.round(query.features[here] @ gallery.features[other].T, 6)
        found = gallery_people[np.lexsort((rng.random(scores.shape), -scores))]
        ids, owner = np.unique(people, return_inverse=True)
        if len(ids) < 2:
            continue
        for i in np.flatnonzero(np.isin(ids, gallery_people)):
            hits = found == ids[i]
            ap = average_precision(hits)
            mine = owner == i
            # every other person counts the same, no matter how many crops they have
            per_person = np.bincount(owner, ap) / np.bincount(owner)
            chance = np.full(mine.sum(), np.delete(per_person, i).mean())
            parts.append((ap[mine], hits[mine, 0].astype(float), chance, people[mine]))
    if not parts:
        raise ValueError("no person is seen in two cameras, cannot measure linkage")
    return Ranking(*map(np.concatenate, zip(*parts, strict=True)))


def labelled_crops(source: VideoSource, min_height: int) -> Iterator[tuple[np.ndarray, int, str]]:
    for camera in source.cameras:
        for clip in source.clips(camera):
            for image, boxes in zip(clip.images, clip.boxes, strict=True):
                for box in boxes:
                    crop = image[box_slice(box, *image.shape[:2])]
                    if box.person_id is not None and crop.size and len(crop) >= min_height:
                        yield crop, box.person_id, camera


class ReidParams(StrictModel):
    min_height: int = Field(default=24, ge=1)
    bootstrap: int = Field(default=1000, ge=100)


class ReidProbe(LeakageProbe):
    """Cross-camera search. A subclass only has to turn crops into unit vectors."""

    batch_size = 16
    Params: type[ReidParams] = ReidParams

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = self.Params(**cfg.params)

    @abstractmethod
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return one row per crop. Gets at most batch_size crops."""

    def collect(self, source: VideoSource) -> Crops:
        features, people, cameras, waiting = [], [], [], []
        for crop, person, camera in labelled_crops(source, self.params.min_height):
            waiting.append(crop)
            people.append(person)
            cameras.append(camera)
            if len(waiting) == self.batch_size:
                features.append(self.embed(waiting))
                waiting = []
        if waiting:
            features.append(self.embed(waiting))
        if not features:
            raise ValueError("no labelled person crops found")
        return Crops(np.concatenate(features), np.array(people), np.array(cameras))

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        raw_crops, anon_crops = self.collect(raw), self.collect(anon)
        return self.compare(raw_crops, raw_crops, anon_crops)

    def compare(
        self,
        reference: Crops,
        gallery: Crops,
        query: Crops,
        extra: dict[str, Ranking] | None = None,
    ) -> list[Metric]:
        """reference is raw video seen by an untrained model and sets what leakage 1 means."""
        base = rank(reference, reference, self.seed)
        attack = rank(query, gallery, self.seed)
        linked = rank(query, query, self.seed)
        if not np.array_equal(base.people, attack.people):
            raise ValueError("raw and anonymized video do not have the same people")

        ids, owner = np.unique(base.people, return_inverse=True)
        people = len(ids)
        above = [np.bincount(owner, r.ap - r.chance) for r in (attack, base)]
        self.per_person = {
            str(i): [float(a), float(b), int(n)]
            for i, a, b, n in zip(ids, *above, np.bincount(owner), strict=True)
        }
        raw_map = self.metric("map_raw", base, base.ap)
        return [
            self.leakage(base, attack, raw_map.ci_low, people),
            raw_map,
            self.metric("map_anon", attack, attack.ap),
            self.metric("map_anon_to_anon", linked, linked.ap),
            self.metric("rank1_raw", base, base.rank1),
            self.metric("rank1_anon", attack, attack.rank1),
            *(self.metric(name, ranking, ranking.ap) for name, ranking in (extra or {}).items()),
            self.metric("map_chance_raw", base, base.chance),
            self.metric("map_chance_anon", attack, attack.chance),
        ]

    def bootstrap(self, people: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Resample people, not crops, because crops of one person are not independent."""
        ids, owner = np.unique(people, return_inverse=True)
        rng = np.random.default_rng(self.seed)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), self.params.bootstrap)
        return draws @ np.bincount(owner, values) / (draws @ np.bincount(owner))

    def metric(self, name: str, ranking: Ranking, values: np.ndarray) -> Metric:
        low, high = np.percentile(self.bootstrap(ranking.people, values), [2.5, 97.5])
        return Metric(
            name=f"{self.cfg.name}.{name}",
            status="ok",
            value=float(values.mean()),
            ci_low=float(low),
            ci_high=float(high),
            n=len(np.unique(ranking.people)),
            higher_is_better=False,
        )

    def leakage(self, base: Ranking, attack: Ranking, raw_low: float, n: int) -> Metric:
        """0 means the attacker is at chance, 1 means as good as on raw video."""
        name = f"{self.cfg.name}.leakage"
        chance = base.chance.mean()
        if raw_low <= chance:
            note = "attacker does not beat chance on raw video, so leakage has no meaning"
            return Metric(name=name, status="failed", higher_is_better=False, note=note)
        value = (attack.ap - attack.chance).mean() / (base.ap - base.chance).mean()
        ratios = self.bootstrap(attack.people, attack.ap - attack.chance) / self.bootstrap(
            base.people, base.ap - base.chance
        )
        low, high = np.percentile(ratios, [2.5, 97.5])
        return Metric(
            name=name,
            status="ok",
            value=float(value),
            ci_low=float(low),
            ci_high=float(high),
            n=n,
            higher_is_better=False,
            note="weak attacker, below 3x chance on raw video" if raw_low < 3 * chance else "",
        )


class ColorReid(ReidProbe):
    """Simple attacker that compares clothing colours in three body parts."""

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.histogram(crop) for crop in crops])

    def histogram(self, crop: np.ndarray) -> np.ndarray:
        small = np.asarray(Image.fromarray(crop).resize((32, 96), Image.Resampling.BILINEAR))
        parts = [
            np.bincount(part[..., c].ravel() // 16, minlength=16)
            for part in np.split(small, 3)
            for c in range(3)
        ]
        # square root makes the dot product less dominated by one big bin
        feature = np.sqrt(np.concatenate(parts).astype(np.float32))
        return feature / np.linalg.norm(feature)

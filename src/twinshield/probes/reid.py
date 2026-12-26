from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image
from pydantic import Field

from twinshield.core.config import ProbeConfig, StrictModel
from twinshield.core.crops import box_slice
from twinshield.core.interfaces import LeakageProbe, VideoSource
from twinshield.core.registry import register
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


def chance_ap(relevant: int, total: int) -> float:
    """Expected average precision of a random ranking."""
    harmonic = float(np.sum(1 / np.arange(1, total + 1)))
    if total == 1:
        return 1.0
    return (harmonic + (relevant - 1) / (total - 1) * (total - harmonic)) / total


def rank(query: Crops, gallery: Crops, seed: int) -> Ranking:
    """Search each query in the crops of all other cameras."""
    rng = np.random.default_rng(seed)
    out: list[tuple[float, float, float, int]] = []
    for feature, person, camera in zip(query.features, query.people, query.cameras, strict=True):
        other = gallery.cameras != camera
        match = gallery.people[other] == person
        if not match.any():
            continue
        # rounding and random order stop ties from following the storage order
        scores = np.round(gallery.features[other] @ feature, 6)
        hits = match[np.lexsort((rng.random(len(scores)), -scores))]
        places = np.flatnonzero(hits) + 1
        ap = float(np.mean(np.arange(1, len(places) + 1) / places))
        out.append((ap, float(hits[0]), chance_ap(len(places), len(hits)), person))
    if not out:
        raise ValueError("no person is seen in two cameras, cannot measure linkage")
    ap, rank1, chance, people = map(np.array, zip(*out, strict=True))
    return Ranking(ap, rank1, chance, people)


class ReidParams(StrictModel):
    min_height: int = Field(default=24, ge=1)
    bootstrap: int = Field(default=1000, ge=100)


class ReidProbe(LeakageProbe):
    """Cross-camera search. A subclass only has to turn crops into unit vectors."""

    batch_size = 16

    def __init__(self, cfg: ProbeConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = ReidParams(**cfg.params)

    @abstractmethod
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return one row per crop. Gets at most batch_size crops."""

    def collect(self, source: VideoSource) -> Crops:
        features, people, cameras, waiting = [], [], [], []
        for camera in source.cameras:
            for clip in source.clips(camera):
                for image, boxes in zip(clip.images, clip.boxes, strict=True):
                    for box in boxes:
                        crop = image[box_slice(box, *image.shape[:2])]
                        if box.person_id is None or not crop.size:
                            continue
                        if crop.shape[0] < self.params.min_height:
                            continue
                        waiting.append(crop)
                        people.append(box.person_id)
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
        base = rank(raw_crops, raw_crops, self.seed)
        attack = rank(anon_crops, raw_crops, self.seed)
        linked = rank(anon_crops, anon_crops, self.seed)
        if not np.array_equal(base.people, attack.people):
            raise ValueError("raw and anonymized video do not have the same people")

        # resample people, not crops, because crops of one person are not independent
        ids, owner = np.unique(base.people, return_inverse=True)
        rng = np.random.default_rng(self.seed)
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), self.params.bootstrap)
        counts = np.bincount(owner)

        def boot(values: np.ndarray) -> np.ndarray:
            return draws @ np.bincount(owner, values) / (draws @ counts)

        def metric(name: str, values: np.ndarray) -> Metric:
            low, high = np.percentile(boot(values), [2.5, 97.5])
            return Metric(
                name=f"{self.cfg.name}.{name}",
                status="ok",
                value=float(values.mean()),
                ci_low=float(low),
                ci_high=float(high),
                n=len(ids),
                higher_is_better=False,
            )

        raw_map = metric("map_raw", base.ap)
        chance = float(base.chance.mean())
        return [
            self.leakage(base, attack, boot, chance, raw_map.ci_low, len(ids)),
            raw_map,
            metric("map_anon", attack.ap),
            metric("map_anon_to_anon", linked.ap),
            metric("rank1_raw", base.rank1),
            metric("rank1_anon", attack.rank1),
            Metric(
                name=f"{self.cfg.name}.map_chance",
                status="ok",
                value=chance,
                n=len(ids),
                higher_is_better=False,
            ),
        ]

    def leakage(self, base, attack, boot, chance: float, raw_low: float, n: int) -> Metric:
        """0 means the attacker is at chance, 1 means as good as on raw video."""
        name = f"{self.cfg.name}.leakage"
        if raw_low <= chance:
            note = "attacker does not beat chance on raw video, so leakage has no meaning"
            return Metric(name=name, status="failed", higher_is_better=False, note=note)
        value = (attack.ap.mean() - chance) / (base.ap.mean() - chance)
        ratios = boot(attack.ap - attack.chance) / boot(base.ap - base.chance)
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


@register("probe", "color_reid")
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

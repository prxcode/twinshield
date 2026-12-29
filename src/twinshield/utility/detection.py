from __future__ import annotations

import numpy as np
from pydantic import Field

from twinshield.core.config import StrictModel, UtilityConfig
from twinshield.core.interfaces import UtilityEvaluator, VideoSource
from twinshield.core.types import Metric
from twinshield.core.yolox import TINY, Yolox, iou


def average_precision(
    found: list[tuple[np.ndarray, np.ndarray]], truth: list[np.ndarray], limit: float = 0.5
) -> float:
    """Area under the precision-recall curve over all frames."""
    scores, correct = [], []
    for (boxes, conf), real in zip(found, truth, strict=True):
        overlap = iou(boxes, real)
        free = np.ones(len(real), dtype=bool)
        for i in np.argsort(-conf):
            hit = False
            if free.any():
                j = int(np.argmax(np.where(free, overlap[i], -1)))
                hit = bool(overlap[i, j] >= limit)
                free[j] &= not hit
            scores.append(conf[i])
            correct.append(hit)
    total = sum(map(len, truth))
    if not total:
        raise ValueError("no labelled people found")
    if not scores:
        return 0.0
    hits = np.array(correct)[np.argsort(-np.array(scores), kind="stable")]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(precision[hits].sum() / total)


class DetectionParams(StrictModel):
    min_score: float = Field(default=0.05, ge=0, le=1)
    nms_iou: float = Field(default=0.5, gt=0, le=1)


class Detection(UtilityEvaluator):
    """Average precision of a YOLOX-tiny person detector at IoU 0.5."""

    Params: type[DetectionParams] = DetectionParams

    def __init__(self, cfg: UtilityConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = self.Params(**cfg.params)
        self.yolox = Yolox(TINY)

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.yolox.detect(image, self.params.min_score, self.params.nms_iou)

    def score(self, source: VideoSource) -> tuple[float, int]:
        found, truth = [], []
        for camera in source.cameras:
            for clip in source.clips(camera):
                for image, boxes in zip(clip.images, clip.boxes, strict=True):
                    found.append(self.detect(image))
                    truth.append(np.array([b.xyxy for b in boxes], dtype=float).reshape(-1, 4))
        return average_precision(found, truth), len(truth)

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        return self.report("detection", "ap50", raw, anon)

    def report(self, name: str, unit: str, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        raw_score, n = self.score(raw)
        anon_score, _ = self.score(anon)
        if raw_score == 0:
            raise ValueError("the detector finds nobody on raw video")
        values = {
            f"{unit}_raw": raw_score,
            f"{unit}_anon": anon_score,
            "relative": anon_score / raw_score,
        }
        return [
            Metric(name=f"{name}.{k}", status="ok", value=v, n=n, higher_is_better=True)
            for k, v in values.items()
        ]

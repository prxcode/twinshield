from __future__ import annotations

import numpy as np
from PIL import Image
from pydantic import Field

from twinshield.core.config import StrictModel, UtilityConfig
from twinshield.core.interfaces import UtilityEvaluator, VideoSource
from twinshield.core.types import Metric
from twinshield.core.weights import Weights, load_onnx

YOLOX = Weights(
    file="yolox_tiny.onnx",
    url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
    sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
)


def iou(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    top_left = np.maximum(boxes[:, None, :2], others[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=-1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=-1)
    other_area = (others[:, 2:] - others[:, :2]).prod(axis=-1)
    return overlap / np.maximum(area[:, None] + other_area[None] - overlap, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, limit: float) -> np.ndarray:
    """Keep the best box of each group of overlapping boxes."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[iou(boxes[best][None], boxes[order])[0] <= limit]
    return np.array(keep, dtype=int)


def decode(output: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn raw YOLOX output into corner boxes and person scores."""
    grids, strides = [], []
    for stride in (8, 16, 32):
        cells = size // stride
        y, x = np.mgrid[:cells, :cells]
        grids.append(np.stack([x.ravel(), y.ravel()], axis=1))
        strides.append(np.full((cells * cells, 1), stride))
    grid, stride = np.concatenate(grids), np.concatenate(strides)
    center = (output[:, :2] + grid) * stride
    half = np.exp(output[:, 2:4]) * stride / 2
    # column 4 is the object score, column 5 is the person class
    return np.hstack([center - half, center + half]), output[:, 4] * output[:, 5]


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
        self.session = load_onnx(YOLOX)
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]

    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        scale = min(self.size / h, self.size / w)
        small = Image.fromarray(image).resize(
            (int(w * scale), int(h * scale)), Image.Resampling.BILINEAR
        )
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.float32)
        canvas[: small.height, : small.width] = np.asarray(small)
        # YOLOX was trained on BGR images with values from 0 to 255
        batch = canvas[..., ::-1].transpose(2, 0, 1)[None].copy()
        boxes, scores = decode(self.session.run(None, {self.input: batch})[0][0], self.size)
        good = scores >= self.params.min_score
        boxes, scores = boxes[good] / scale, scores[good]
        keep = nms(boxes, scores, self.params.nms_iou)
        return boxes[keep], scores[keep]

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

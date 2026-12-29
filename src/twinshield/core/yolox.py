from __future__ import annotations

import numpy as np
from PIL import Image

from twinshield.core.weights import Weights, load_onnx

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
TINY = Weights(
    file="yolox_tiny.onnx",
    url=URL + "yolox_tiny.onnx",
    sha256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
)
MEDIUM = Weights(
    file="yolox_m.onnx",
    url=URL + "yolox_m.onnx",
    sha256="21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f",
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


class Yolox:
    """Person detector."""

    def __init__(self, weights: Weights) -> None:
        self.session = load_onnx(weights)
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]

    def detect(
        self, image: np.ndarray, min_score: float, nms_iou: float
    ) -> tuple[np.ndarray, np.ndarray]:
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
        good = scores >= min_score
        boxes, scores = boxes[good] / scale, scores[good]
        keep = nms(boxes, scores, nms_iou)
        return boxes[keep], scores[keep]

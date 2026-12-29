from __future__ import annotations

import hashlib
import json
from itertools import product

import numpy as np

from twinshield.core.weights import weights_dir
from twinshield.core.yolox import MEDIUM, Yolox, nms

MIN_SCORE = 0.1
NMS_IOU = 0.6


def tiles(height: int, width: int) -> list[tuple[int, int, int, int]]:
    """The whole image and six overlapping parts of it, so that far people are found too."""
    size = min(height, width) * 8 // 9
    xs = np.linspace(0, width - size, 3).astype(int)
    ys = np.linspace(0, height - size, 2).astype(int)
    parts = [(int(x), int(y), int(x) + size, int(y) + size) for y, x in product(ys, xs)]
    return [(0, 0, width, height), *parts]


class PeopleFinder:
    """Finds people without using dataset labels. Results are cached, only boxes are stored."""

    def __init__(self) -> None:
        self.yolox = Yolox(MEDIUM)
        self.cache_file = weights_dir() / "people_boxes.jsonl"
        self.settings = f"{MEDIUM.sha256} {MIN_SCORE} {NMS_IOU}"
        self.cache: dict[str, list] = {}
        if self.cache_file.exists():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                self.cache.update(json.loads(line))

    def find(self, image: np.ndarray) -> np.ndarray:
        key = hashlib.sha256(f"{self.settings} {image.shape}".encode() + image.tobytes())
        key = key.hexdigest()
        if key not in self.cache:
            self.cache[key] = self.search(image).round(1).tolist()
            with self.cache_file.open("a", encoding="utf-8") as out:
                out.write(json.dumps({key: self.cache[key]}) + "\n")
        return np.array(self.cache[key], dtype=float).reshape(-1, 4)

    def search(self, image: np.ndarray) -> np.ndarray:
        boxes, scores = [], []
        for x1, y1, x2, y2 in tiles(*image.shape[:2]):
            found, score = self.yolox.detect(image[y1:y2, x1:x2], MIN_SCORE, NMS_IOU)
            boxes.append(found + [x1, y1, x1, y1])
            scores.append(score)
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        return boxes[nms(boxes, scores, NMS_IOU)]

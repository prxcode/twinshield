from __future__ import annotations

import numpy as np
from pydantic import Field
from scipy.optimize import linear_sum_assignment

from twinshield.core.idf1 import idf1
from twinshield.core.interfaces import VideoSource
from twinshield.core.types import Metric
from twinshield.core.yolox import iou
from twinshield.utility.detection import Detection, DetectionParams


class TrackingParams(DetectionParams):
    min_score: float = Field(default=0.3, ge=0, le=1)
    # how far a person may move between frames, in box heights
    max_move: float = Field(default=0.7, gt=0)
    max_missed: int = Field(default=2, ge=0)


def link(frames: list[np.ndarray], max_move: float, max_missed: int) -> list[np.ndarray]:
    """Give each box a track number by following nearby boxes of similar size."""
    boxes = np.zeros((0, 4))
    speed = np.zeros((0, 4))
    ids = np.zeros(0, dtype=int)
    missed = np.zeros(0, dtype=int)
    count = 0
    out = []
    for new in frames:
        guess = boxes + speed
        given = np.full(len(new), -1)
        step = np.zeros((len(new), 4))
        if len(new) and len(guess):
            middle, old_middle = ((b[:, :2] + b[:, 2:]) / 2 for b in (new, guess))
            centers = middle[:, None] - old_middle[None]
            height = new[:, 3] - new[:, 1]
            old_height = guess[:, 3] - guess[:, 1]
            cost = np.linalg.norm(centers, axis=-1) / height[:, None]
            cost = cost + np.abs(np.log(height[:, None] / np.maximum(old_height[None], 1)))
            rows, cols = linear_sum_assignment(np.minimum(cost, max_move))
            good = cost[rows, cols] < max_move
            rows, cols = rows[good], cols[good]
            given[rows] = ids[cols]
            step[rows] = (new[rows] - boxes[cols]) / (missed[cols, None] + 1)
            left = np.setdiff1d(np.arange(len(ids)), cols)
        else:
            left = np.arange(len(ids))
        fresh = given < 0
        given[fresh] = count + np.arange(fresh.sum())
        count += int(fresh.sum())
        left = left[missed[left] < max_missed]
        boxes = np.concatenate([new, guess[left]])
        speed = np.concatenate([step, speed[left]])
        ids = np.concatenate([given, ids[left]])
        missed = np.concatenate([np.zeros(len(new), dtype=int), missed[left] + 1])
        out.append(given)
    return out


class Tracking(Detection):
    """Detects and follows people inside each camera, scored with IDF1."""

    Params = TrackingParams

    def score(self, source: VideoSource) -> tuple[float, int]:
        shared: dict[tuple[str, int, int], int] = {}
        found = real = count = 0
        for camera in source.cameras:
            frames, truth, times = [], [], []
            for clip in source.clips(camera):
                times += clip.timestamps
                for image, boxes in zip(clip.images, clip.boxes, strict=True):
                    frames.append(self.detect(image)[0])
                    truth.append(boxes)
            if len(times) < 2 or np.median(np.diff(times)) > 1:
                raise ValueError("tracking needs frames that are at most 1 second apart")
            ids = link(frames, self.params.max_move, self.params.max_missed)
            for boxes, numbers, people in zip(frames, ids, truth, strict=True):
                found += len(boxes)
                real += len(people)
                count += 1
                if not len(boxes) or not people:
                    continue
                overlap = iou(boxes, np.array([p.xyxy for p in people], dtype=float))
                rows, cols = linear_sum_assignment(-overlap)
                for i, j in zip(rows, cols, strict=True):
                    if overlap[i, j] >= 0.5:
                        key = (camera, int(numbers[i]), people[j].track_id)
                        shared[key] = shared.get(key, 0) + 1
        if not real:
            raise ValueError("no labelled people found")
        if not shared:
            return 0.0, count
        rows = {k: i for i, k in enumerate(dict.fromkeys((c, t) for c, t, _ in shared))}
        cols = {k: i for i, k in enumerate(dict.fromkeys((c, p) for c, _, p in shared))}
        table = np.zeros((len(rows), len(cols)))
        for (camera, track, person), n in shared.items():
            table[rows[camera, track], cols[camera, person]] = n
        return idf1(table, found, real), count

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        return self.report("tracking", "idf1", raw, anon)

from __future__ import annotations

import numpy as np

from twinshield.core.crops import box_slice
from twinshield.core.interfaces import UtilityEvaluator, VideoSource
from twinshield.core.types import Metric


class Coverage(UtilityEvaluator):
    """Counts labelled people that the anonymizer did not hide."""

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        shares = []
        for camera in anon.cameras:
            for clip in anon.clips(camera):
                if "hidden" not in clip.meta:
                    raise ValueError("this anonymizer does not say which areas it changed")
                for image, boxes, hidden in zip(
                    clip.images, clip.boxes, clip.meta["hidden"], strict=True
                ):
                    changed = np.zeros(image.shape[:2], dtype=bool)
                    for x1, y1, x2, y2 in hidden:
                        changed[y1:y2, x1:x2] = True
                    for box in boxes:
                        part = changed[box_slice(box, *changed.shape)]
                        if part.size:
                            shares.append(part.mean())
        if not shares:
            raise ValueError("no labelled people found")
        shares = np.array(shares)
        values = {"partly_visible": shares < 0.9, "fully_visible": shares < 0.1}
        return [
            Metric(
                name=f"coverage.{k}",
                status="ok",
                value=float(v.mean()),
                n=len(shares),
                higher_is_better=False,
            )
            for k, v in values.items()
        ]

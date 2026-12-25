from __future__ import annotations

import numpy as np
from pydantic import Field

from twinshield.core.config import StrictModel, UtilityConfig
from twinshield.core.crops import box_slice
from twinshield.core.interfaces import UtilityEvaluator, VideoSource
from twinshield.core.registry import register
from twinshield.core.types import Metric


class MotionParams(StrictModel):
    threshold: int = Field(default=30, ge=1, le=255)
    background_frames: int = Field(default=25, ge=3)


@register("utility", "motion")
class Motion(UtilityEvaluator):
    """Finds moving people by background subtraction and compares them with the true boxes."""

    def __init__(self, cfg: UtilityConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = MotionParams(**cfg.params)

    def background(self, source: VideoSource, camera: str) -> np.ndarray:
        total = sum(len(clip) for clip in source.clips(camera))
        step = max(1, total // self.params.background_frames)
        frames, i = [], 0
        for clip in source.clips(camera):
            for image in clip.images:
                if i % step == 0 and len(frames) < self.params.background_frames:
                    frames.append(image)
                i += 1
        return np.median(np.stack(frames), axis=0)

    def score(self, source: VideoSource) -> tuple[float, int]:
        overlap = union = count = 0
        for camera in source.cameras:
            background = self.background(source, camera)
            for clip in source.clips(camera):
                for image, boxes in zip(clip.images, clip.boxes, strict=True):
                    moving = np.abs(image - background).max(axis=-1) > self.params.threshold
                    truth = np.zeros_like(moving)
                    for box in boxes:
                        truth[box_slice(box, *truth.shape)] = True
                    overlap += int((moving & truth).sum())
                    union += int((moving | truth).sum())
                    count += 1
        if not union:
            raise ValueError("no people and no motion found")
        return overlap / union, count

    def evaluate(self, raw: VideoSource, anon: VideoSource) -> list[Metric]:
        raw_iou, n = self.score(raw)
        anon_iou, _ = self.score(anon)
        if raw_iou == 0:
            raise ValueError("motion does not match any person on raw video")
        values = {"iou_raw": raw_iou, "iou_anon": anon_iou, "relative": anon_iou / raw_iou}
        return [
            Metric(name=f"motion.{k}", status="ok", value=v, n=n, higher_is_better=True)
            for k, v in values.items()
        ]

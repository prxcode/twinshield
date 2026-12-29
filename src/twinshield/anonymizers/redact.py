from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter
from pydantic import Field

from twinshield.core.config import AnonymizerConfig, StrictModel
from twinshield.core.crops import box_slice, corners
from twinshield.core.interfaces import Anonymizer
from twinshield.core.people import PeopleFinder
from twinshield.core.types import Clip, PersonBox


class RedactParams(StrictModel):
    # extra border around each box, as a fraction of its size
    pad: float = Field(default=0.05, ge=0)
    # dataset uses the true boxes, detected finds people itself and can miss some
    boxes: Literal["dataset", "detected"] = "dataset"


class BoxRedactor(Anonymizer):
    Params: type[RedactParams] = RedactParams

    def __init__(self, cfg: AnonymizerConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = self.Params(**cfg.params)
        self.finder = PeopleFinder() if self.params.boxes == "detected" else None

    def areas(self, image: np.ndarray, boxes: list[PersonBox]) -> list[tuple[slice, slice]]:
        if self.finder:
            boxes = [PersonBox(tuple(b), track_id=-1) for b in self.finder.find(image)]
        found = [box_slice(b, *image.shape[:2], pad=self.params.pad) for b in boxes]
        return [area for area in found if image[area].size]

    @abstractmethod
    def redact(self, crop: np.ndarray) -> np.ndarray: ...

    def anonymize(self, clip: Clip) -> Clip:
        images = clip.images.copy()
        hidden = []
        for source, image, boxes in zip(clip.images, images, clip.boxes, strict=True):
            areas = self.areas(source, boxes)
            for area in areas:
                image[area] = self.redact(source[area])
            hidden.append([corners(area) for area in areas])
        return replace(clip, images=images, meta={**clip.meta, "hidden": hidden})


class NoOp(Anonymizer):
    """Changes nothing. Used to check that leakage comes out as 1."""

    def anonymize(self, clip: Clip) -> Clip:
        return replace(clip, images=clip.images.copy())


class SolidParams(RedactParams):
    color: tuple[int, int, int] = (0, 0, 0)


class Solid(BoxRedactor):
    Params = SolidParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.array(self.params.color, dtype=np.uint8), crop.shape)


class BlurParams(RedactParams):
    # blur radius as a fraction of the box width
    strength: float = Field(default=0.25, gt=0)


class Blur(BoxRedactor):
    Params = BlurParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        radius = self.params.strength * crop.shape[1]
        return np.asarray(Image.fromarray(crop).filter(ImageFilter.GaussianBlur(radius)))


class PixelateParams(RedactParams):
    # number of blocks across the box width
    blocks: int = Field(default=4, ge=1)


class Pixelate(BoxRedactor):
    Params = PixelateParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        cols = min(self.params.blocks, w)
        rows = max(1, round(cols * h / w))
        small = Image.fromarray(crop).resize((cols, rows), Image.Resampling.BOX)
        return np.asarray(small.resize((w, h), Image.Resampling.NEAREST))

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace

import numpy as np
from PIL import Image, ImageFilter
from pydantic import Field

from twinshield.core.config import AnonymizerConfig, StrictModel
from twinshield.core.crops import box_slice
from twinshield.core.interfaces import Anonymizer
from twinshield.core.registry import register
from twinshield.core.types import Clip


class RedactParams(StrictModel):
    # extra border around each box, as a fraction of its size
    pad: float = Field(default=0.05, ge=0)


class BoxRedactor(Anonymizer):
    Params: type[RedactParams] = RedactParams

    def __init__(self, cfg: AnonymizerConfig, seed: int) -> None:
        super().__init__(cfg, seed)
        self.params = self.Params(**cfg.params)

    @abstractmethod
    def redact(self, crop: np.ndarray) -> np.ndarray: ...

    def anonymize(self, clip: Clip) -> Clip:
        images = clip.images.copy()
        for source, image, boxes in zip(clip.images, images, clip.boxes, strict=True):
            for box in boxes:
                area = box_slice(box, *image.shape[:2], pad=self.params.pad)
                if source[area].size:
                    image[area] = self.redact(source[area])
        return replace(clip, images=images)


@register("anonymizer", "none")
class NoOp(Anonymizer):
    """Changes nothing. Used to check that leakage comes out as 1."""

    def anonymize(self, clip: Clip) -> Clip:
        return replace(clip, images=clip.images.copy())


class SolidParams(RedactParams):
    color: tuple[int, int, int] = (0, 0, 0)


@register("anonymizer", "solid")
class Solid(BoxRedactor):
    Params = SolidParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.array(self.params.color, dtype=np.uint8), crop.shape)


class BlurParams(RedactParams):
    # blur radius as a fraction of the box width
    strength: float = Field(default=0.25, gt=0)


@register("anonymizer", "blur")
class Blur(BoxRedactor):
    Params = BlurParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        radius = self.params.strength * crop.shape[1]
        return np.asarray(Image.fromarray(crop).filter(ImageFilter.GaussianBlur(radius)))


class PixelateParams(RedactParams):
    # number of blocks across the box width
    blocks: int = Field(default=4, ge=1)


@register("anonymizer", "pixelate")
class Pixelate(BoxRedactor):
    Params = PixelateParams

    def redact(self, crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        cols = min(self.params.blocks, w)
        rows = max(1, round(cols * h / w))
        small = Image.fromarray(crop).resize((cols, rows), Image.Resampling.BOX)
        return np.asarray(small.resize((w, h), Image.Resampling.NEAREST))

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from twinshield.core.config import SourceConfig
from twinshield.core.types import Clip, PersonBox


@dataclass(frozen=True)
class FrameRecord:
    frame_id: int
    timestamp: float
    path: Path
    boxes: list[PersonBox]


def pick_cameras(wanted: Sequence[str], available: Sequence[str]) -> list[str]:
    missing = sorted(set(wanted) - set(available))
    if missing:
        raise ValueError(f"cameras not in dataset: {', '.join(missing)}")
    return [c for c in available if not wanted or c in wanted]


def split_frames(frames: Sequence, split: str) -> Sequence:
    """Split by time: first 60% train, next 10% val, last 30% test."""
    a, b = len(frames) * 6 // 10, len(frames) * 7 // 10
    return {"train": frames[:a], "val": frames[a:b], "test": frames[b:], "all": frames}[split]


def make_clips(camera_id: str, records: Sequence[FrameRecord], cfg: SourceConfig) -> Iterator[Clip]:
    for start in range(0, len(records), cfg.clip_len - cfg.clip_overlap):
        part = records[start : start + cfg.clip_len]
        images = []
        for record in part:
            with Image.open(record.path) as image:
                images.append(np.asarray(image.convert("RGB")))
        yield Clip(
            camera_id=camera_id,
            frame_ids=[r.frame_id for r in part],
            timestamps=[r.timestamp for r in part],
            images=np.stack(images),
            boxes=[r.boxes for r in part],
        )
        if start + cfg.clip_len >= len(records):
            break

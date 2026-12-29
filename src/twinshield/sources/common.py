from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    # areas changed by the anonymizer, None for original video
    hidden: list | None = None


def pick_cameras(wanted: Sequence[str], available: Sequence[str]) -> list[str]:
    missing = sorted(set(wanted) - set(available))
    if missing:
        raise ValueError(f"cameras not in dataset: {', '.join(missing)}")
    return [c for c in available if not wanted or c in wanted]


def split_frames(frames: Sequence, split: str) -> Sequence:
    """Split by time: first 60% train, next 10% val, last 30% test."""
    a, b = len(frames) * 6 // 10, len(frames) * 7 // 10
    return {"train": frames[:a], "val": frames[a:b], "test": frames[b:], "all": frames}[split]


READ_AHEAD = 8


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_all(paths: Sequence[Path]) -> Iterator[np.ndarray]:
    """Load images in order, with a few of them read ahead on other threads."""
    with ThreadPoolExecutor(READ_AHEAD) as pool:
        waiting: deque = deque()
        for path in paths:
            waiting.append(pool.submit(load_image, path))
            if len(waiting) > READ_AHEAD:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def make_clips(camera_id: str, records: Sequence[FrameRecord], cfg: SourceConfig) -> Iterator[Clip]:
    loader = load_all([r.path for r in records])
    images: deque[np.ndarray] = deque()
    step = cfg.clip_len - cfg.clip_overlap
    for start in range(0, len(records), step):
        part = records[start : start + cfg.clip_len]
        while len(images) < len(part):
            images.append(next(loader))
        yield Clip(
            camera_id=camera_id,
            frame_ids=[r.frame_id for r in part],
            timestamps=[r.timestamp for r in part],
            images=np.stack(images),
            boxes=[r.boxes for r in part],
            meta={} if part[0].hidden is None else {"hidden": [r.hidden for r in part]},
        )
        if start + cfg.clip_len >= len(records):
            break
        for _ in range(step):
            images.popleft()

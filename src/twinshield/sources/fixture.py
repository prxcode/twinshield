from __future__ import annotations

from pathlib import Path

import numpy as np

from twinshield.core.types import Clip, PersonBox
from twinshield.sources.saved import ClipWriter

HEIGHT, WIDTH = 160, 240
BOX_H, BOX_W = 48, 18


def make_fixture(root: Path, people: int = 16, cameras: int = 3, frames: int = 40, seed: int = 0):
    """Draw fake people walking in several cameras. Each person keeps the same clothes.

    The second half of the people replaces the first half when the test part starts.
    """
    rng = np.random.default_rng(seed)
    clothes = rng.integers(30, 226, (people, 2, 3))
    writer = ClipWriter(root)
    for cam in range(cameras):
        background = rng.integers(90, 130, (HEIGHT, WIDTH, 3))
        light = rng.uniform(0.85, 1.15)
        tracks = rng.permutation(people)
        x = rng.uniform(0, WIDTH - BOX_W, people)
        y = rng.uniform(0, HEIGHT - BOX_H, people)
        speed = rng.uniform(2, 6, people) * rng.choice([-1, 1], people)
        for t in range(frames):
            image = background.astype(float)
            boxes = []
            # draw far people first so near ones cover them
            here = [p for p in np.argsort(y) if (p >= people // 2) == (t >= frames * 7 // 10)]
            for p in here:
                # walk back and forth between the two walls
                left = int(abs((x[p] + speed[p] * t) % (2 * (WIDTH - BOX_W)) - (WIDTH - BOX_W)))
                top = int(y[p])
                image[top : top + 10, left + 4 : left + 14] = (200, 160, 130)
                image[top + 10 : top + 28, left : left + BOX_W] = clothes[p, 0]
                image[top + 28 : top + BOX_H, left + 2 : left + 16] = clothes[p, 1]
                xyxy = (left, top, left + BOX_W, top + BOX_H)
                boxes.append(PersonBox(xyxy, track_id=int(tracks[p]), person_id=int(p)))
            image = image * light + rng.normal(0, 4, image.shape)
            writer.add(
                Clip(
                    camera_id=f"cam{cam + 1}",
                    frame_ids=[t],
                    timestamps=[t / 2],
                    images=image.clip(0, 255).astype(np.uint8)[None],
                    boxes=[boxes],
                )
            )
    writer.close()

"""Draw the example images in the README from the fake dataset.

The last image needs the synthetic extra and a GPU.
"""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from twinshield.core.config import AnonymizerConfig, SourceConfig
from twinshield.core.registry import lookup
from twinshield.sources.fixture import make_fixture
from twinshield.sources.saved import SavedSource

OUT = Path(__file__).parent.parent / "docs" / "images"
CAMERA, FRAME = "cam1", 4
AREA = (60, 40, 220, 160)
SCALE = 3
# The pose model sees no person in the fake figures, so the pose is written by hand.
# Places inside the box: nose, neck, right arm, left arm, right leg, left leg, eyes, ears.
JOINTS = [
    (0.50, 0.10), (0.50, 0.19), (0.24, 0.20), (0.14, 0.35), (0.16, 0.49), (0.76, 0.20),
    (0.86, 0.35), (0.84, 0.49), (0.35, 0.52), (0.32, 0.72), (0.28, 0.93), (0.65, 0.52),
    (0.68, 0.72), (0.72, 0.93), (0.45, 0.08), (0.55, 0.08), (0.38, 0.09), (0.62, 0.09),
]  # fmt: skip


def save(image: Image.Image, name: str) -> None:
    image.save(OUT / f"{name}.png", optimize=True)


def enlarge(image: np.ndarray) -> Image.Image:
    crop = Image.fromarray(image).crop(AREA)
    return crop.resize((crop.width * SCALE, crop.height * SCALE), Image.Resampling.NEAREST)


def draw_synthetic(source: SavedSource, clip) -> Image.Image:
    from twinshield.anonymizers.synthetic import empty_background

    params = {"boxes": "dataset"}
    method = lookup("anonymizer", "synthetic")(AnonymizerConfig(name="synthetic", params=params), 0)
    clips = list(source.clips(CAMERA))
    found = [np.array([b.xyxy for b in c.boxes[0]], dtype=float) for c in clips]
    hidden = [method.areas(f, c.images[0]) for f, c in zip(found, clips, strict=True)]
    plate = np.asarray(enlarge(empty_background([c.images[0] for c in clips], hidden)))

    # far people first, so that near ones cover them
    people = found[FRAME][np.argsort(found[FRAME][:, 3])]
    left, top = AREA[:2]
    boxes = (people - [left, top, left, top]) * SCALE
    size = boxes[:, 2:] - boxes[:, :2]
    joints = [
        np.column_stack([np.array(JOINTS) * s + b[:2], np.ones(len(JOINTS))])
        for b, s in zip(boxes, size, strict=True)
    ]
    image = plate.copy()
    names = method.identities(CAMERA, FRAME, people, clip.boxes[0])
    method.draw(image, plate, boxes, method.areas(boxes, image), joints, names)
    return Image.fromarray(image)


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder) / "fixture"
    make_fixture(root)
    source = SavedSource(SourceConfig(name="saved", root=root, split="all"))
    clip = list(source.clips(CAMERA))[FRAME]
    OUT.mkdir(exist_ok=True)
    for name in ("none", "blur", "pixelate", "solid"):
        method = lookup("anonymizer", name)(AnonymizerConfig(name=name), 0)
        save(enlarge(method.anonymize(clip).images[0]), name)
    save(draw_synthetic(source, clip), "synthetic")

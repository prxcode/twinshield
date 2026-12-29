from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw

from twinshield.core.weights import Weights, load_onnx

RTMPOSE = Weights(
    file="rtmpose_m.onnx",
    url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
    sha256="5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
    member="20230831/rtmpose_onnx/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504/end2end.onnx",
)
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
WIDTH, HEIGHT = 192, 256
MIN_SCORE = 0.3

# The drawing for the generator has 18 joints: nose, neck, right arm, left arm, right leg,
# left leg, eyes and ears. These are the matching COCO joints without the neck.
NECK = 1
FROM_COCO = [0, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]  # fmt: skip
COLORS = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(i / 18, 1, 1)) for i in range(18)]


class PoseFinder:
    """Finds the joints of one person with RTMPose."""

    def __init__(self) -> None:
        self.session = load_onnx(RTMPOSE)

    def find(self, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Return 18 rows of x, y and score, in pixels of the image."""
        x1, y1, x2, y2 = box
        height = 1.25 * max(y2 - y1, (x2 - x1) * HEIGHT / WIDTH)
        scale = height / HEIGHT
        left, top = (x1 + x2 - WIDTH * scale) / 2, (y1 + y2 - height) / 2
        crop = Image.fromarray(image).transform(
            (WIDTH, HEIGHT),
            Image.Transform.AFFINE,
            (scale, 0, left, 0, scale, top),
            Image.Resampling.BILINEAR,
        )
        batch = ((np.asarray(crop, dtype=np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        # the model gives one score per half pixel for each direction
        along_x, along_y = (v[0] for v in self.session.run(None, {"input": batch}))
        x, y = along_x.argmax(axis=1) / 2, along_y.argmax(axis=1) / 2
        score = np.minimum(along_x.max(axis=1), along_y.max(axis=1))
        coco = np.column_stack([x * scale + left, y * scale + top, score])
        return add_neck(coco)


def add_neck(coco: np.ndarray) -> np.ndarray:
    neck = (coco[5] + coco[6]) / 2
    neck[2] = min(coco[5, 2], coco[6, 2])
    return np.insert(coco[FROM_COCO], NECK, neck, axis=0)


def usable(joints: np.ndarray) -> bool:
    """A few single joints would only give loose body parts."""
    good = joints[:, 2] >= MIN_SCORE
    return bool(good[NECK] and good.sum() >= 8)


def draw_pose(joints: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Coloured stick figure in the style that the pose ControlNet was trained on."""
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for color, (a, b) in zip(COLORS, LIMBS, strict=False):
        if min(joints[a, 2], joints[b, 2]) >= MIN_SCORE:
            dark = tuple(int(0.6 * c) for c in color)
            draw.line([*joints[a, :2], *joints[b, :2]], fill=dark, width=8)
    for color, (x, y, score) in zip(COLORS, joints, strict=True):
        if score >= MIN_SCORE:
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
    return image


def draw_body(joints: np.ndarray, size: tuple[int, int], person_height: float) -> Image.Image:
    """White area where the new person may be drawn. It only depends on the pose."""
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    good = joints[:, 2] >= MIN_SCORE
    radius = 0.07 * person_height

    def dot(x: float, y: float, r: float) -> None:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    for a, b in [*LIMBS[:12], (2, 8), (5, 11), (8, 11), (2, 11), (5, 8)]:
        if good[a] and good[b]:
            draw.line([*joints[a, :2], *joints[b, :2]], fill=255, width=round(2 * radius))
    for x, y, _ in joints[good]:
        dot(x, y, radius)
    face = [j for j in (0, 14, 15, 16, 17) if good[j]]
    if face:
        x, y = joints[face, :2].mean(axis=0)
        dot(x, y - 0.3 * radius, 1.4 * radius)
    for ankle in (10, 13):
        if good[ankle]:
            dot(joints[ankle, 0], joints[ankle, 1] + 0.5 * radius, radius)
    return image

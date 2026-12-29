from __future__ import annotations

import math

from twinshield.core.types import PersonBox


def box_slice(box: PersonBox, height: int, width: int, pad: float = 0.0) -> tuple[slice, slice]:
    """Rows and columns of a box, cut to the image. Empty if the box is outside."""
    x1, y1, x2, y2 = box.xyxy
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    left, right = max(0, math.floor(x1 - px)), min(width, math.ceil(x2 + px))
    top, bottom = max(0, math.floor(y1 - py)), min(height, math.ceil(y2 + py))
    return slice(top, max(top, bottom)), slice(left, max(left, right))


def corners(area: tuple[slice, slice]) -> tuple[int, int, int, int]:
    rows, cols = area
    return cols.start, rows.start, cols.stop, rows.stop

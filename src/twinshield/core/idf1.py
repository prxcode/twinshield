from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def idf1(shared: np.ndarray, found: int, real: int) -> float:
    """shared[i, j] counts the boxes that found track i and real person j have in common.

    Each found track is paired with at most one person. 1 means every box got the right identity.
    """
    if not found or not real:
        return 0.0
    rows, cols = linear_sum_assignment(-shared)
    return float(2 * shared[rows, cols].sum() / (found + real))

"""The single peak-search implementation used by every method."""

from __future__ import annotations

import numpy as np


def argmax_abs(a: np.ndarray) -> int:
    """Index of the first maximum of |a| (first occurrence, deterministic)."""
    return int(np.argmax(np.abs(a)))


def argmax_abs_2d(a: np.ndarray) -> tuple[int, int]:
    """(row, column) of the first maximum of |a| in C order; same rule as argmax_abs."""
    k = int(np.argmax(np.abs(a)))
    return divmod(k, a.shape[1])

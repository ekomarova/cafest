"""The single peak-search implementation used by every method."""

from __future__ import annotations

import numpy as np


def argmax_abs(a: np.ndarray) -> int:
    """Index of the first maximum of |a| (first occurrence, deterministic)."""
    return int(np.argmax(np.abs(a)))

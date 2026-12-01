"""Peak of |A(f)| in a frequency interval by repeated zooming of a dense grid (plain NumPy, no cafest imports)."""

from __future__ import annotations

import numpy as np

from .direct import caf_direct


def peak_by_zoom(
    ref: np.ndarray,
    rx: np.ndarray,
    fs: float,
    f_lo: float,
    f_hi: float,
    lag: int = 0,
    points: int = 101,
    rounds: int = 8,
) -> float:
    """Frequency (Hz) of the largest |A(lag, f)| in [f_lo, f_hi] found with `points` nodes per round.

    Each round evaluates the direct sum on a grid over the current interval and keeps the two cells around the best
    node, so the interval shrinks by a factor of (points - 1) / 2 per round. Like any grid search it assumes one peak
    wider than a cell in the interval.
    """
    for _ in range(rounds):
        f = np.linspace(f_lo, f_hi, points)
        j = int(np.argmax(np.abs(caf_direct(ref, rx, f, fs, lag))))
        step = f[1] - f[0]
        f_lo, f_hi = f[j] - step, f[j] + step
    return 0.5 * (f_lo + f_hi)

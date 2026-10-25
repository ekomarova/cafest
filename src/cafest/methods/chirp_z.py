"""czt: chirp z-transform on the band [f_min, f_max] with step df (scipy.signal.czt through the backend).

Reference: Rabiner, Schafer and Rader 1969 [7] (numbered as in docs/OVERVIEW.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import backend
from ..core.api import LIBRARY, Result, Stages, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs, argmax_abs_2d
from . import common


@register(
    "czt",
    LIBRARY,
    "CZT in the band with step df (Rabiner et al. 1969 [7]; mode B: one CZT per lag, strong baseline)",
    modes=("A", "B"),
)
def chirp_z(
    s1: np.ndarray,
    s2: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
    **_: Any,
) -> Result:
    """Peak of the chirp z-transform on the grid band (mode B: one transform per lag)."""
    w = np.exp(-2j * np.pi * grid.df / grid.fs)  # z_m = a * w^{-m}; X_m = sum p[n] z_m^{-n}
    a = np.exp(2j * np.pi * grid.f_min / grid.fs)
    if lags is not None:
        lo, hi = lags
        caf = np.empty((hi - lo + 1, grid.n_points), dtype=backend.DTYPE)
        width = backend.fast_len(s1.shape[0] + grid.n_points - 1)  # internal FFT length of the CZT
        step = common.lags_per_chunk(width, mem_budget_mb, copies=4)
        for c0 in range(lo, hi + 1, step):
            c1 = min(hi, c0 + step - 1)
            with stages("pre"):
                p = common.lag_products(s1, s2, (c0, c1))
            with stages("fft"):
                caf[c0 - lo : c1 - lo + 1] = backend.czt(p, m=grid.n_points, w=w, a=a, axis=-1)
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(grid.freqs()[j]), float(lo + i), {"lags_per_chunk": step}, caf)
    with stages("pre"):
        p = s2 * np.conj(s1)
    with stages("fft"):
        caf = backend.czt(p, m=grid.n_points, w=w, a=a)
    with stages("post"):
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {}, caf)

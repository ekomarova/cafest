"""czt: chirp z-transform on the band [f_min, f_max] with step df (scipy.signal.czt).

Reference: Rabiner, Schafer and Rader 1969 [7] (numbered as in docs/OVERVIEW.md).
"""

from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.signal

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs, argmax_abs_2d
from . import common


@register(
    "czt",
    "CZT in the band with step df (Rabiner et al. 1969 [7]; with lags: one CZT per lag, strong baseline)",
    lag_search=True,
)
def chirp_z(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
) -> Result:
    """Peak of the chirp z-transform on the grid band.

    Run through ``cafest.estimate("czt", ref, rx, grid, ...)``. With `lags`, one transform per lag.

    Parameters
    ----------
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. Default: 256.0.

    Returns
    -------
    Result
        `caf`: the CAF on the grid. diagnostics: with `lags` lags_per_chunk.

    Examples
    --------
    >>> cafest.estimate("czt", ref, rx, grid).f_hat
    """
    w = np.exp(-2j * np.pi * grid.df / grid.fs)  # z_m = a * w^{-m}; X_m = sum p[n] z_m^{-n}
    a = np.exp(2j * np.pi * grid.f_min / grid.fs)
    if lags is not None:
        lo, hi = lags
        caf = np.empty((hi - lo + 1, grid.n_points), dtype=np.complex128)
        width = scipy.fft.next_fast_len(ref.shape[0] + grid.n_points - 1, real=False)  # internal FFT length of the CZT
        step = common.lags_per_chunk(width, mem_budget_mb, copies=4)
        for c0 in range(lo, hi + 1, step):
            c1 = min(hi, c0 + step - 1)
            with stages("pre"):
                p = common.lag_products(ref, rx, (c0, c1))
            with stages("fft"):
                caf[c0 - lo : c1 - lo + 1] = scipy.signal.czt(p, m=grid.n_points, w=w, a=a, axis=-1)
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(grid.freqs()[j]), lo + i, {"lags_per_chunk": step}, caf)
    with stages("pre"):
        p = rx * np.conj(ref)
    with stages("fft"):
        caf = scipy.signal.czt(p, m=grid.n_points, w=w, a=a)
    with stages("post"):
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {}, caf)

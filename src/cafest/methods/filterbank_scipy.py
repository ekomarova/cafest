"""filterbank-scipy: the same filter-bank algorithm with scipy.signal.oaconvolve as
convolution."""

from __future__ import annotations

import numpy as np
import scipy.signal

from .. import filter_bank
from ..core.api import Result, Stages, register, stage
from ..core.grid import GridSpec
from ..core.lags import check_lags
from ..core.peak import argmax_abs, argmax_abs_2d


def caf_filterbank_scipy(
    ref: np.ndarray,
    rx: np.ndarray,
    freqs: np.ndarray,
    fs: float,
    lags: tuple[int, int] = (0, 0),
    mem_budget_mb: float = 256.0,
    stages: Stages | None = None,
) -> np.ndarray:
    """A(lag, f) for lag in [lags[0], lags[1]] and every f in freqs: array (n_lags, F), via scipy oaconvolve."""
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = check_lags(lags, m, nx)
    o0, o1 = filter_bank.out_index(lo, m), filter_bank.out_index(hi, m)
    nf = freqs.shape[0]
    out = np.empty((hi - lo + 1, nf), dtype=np.complex128)
    # oaconvolve output per filter is (nx + m - 1); keep the same memory rule as filterbank-overlap-save
    fc = max(1, int(mem_budget_mb * 1024 * 1024 // (3 * 16 * (nx + m - 1))))
    for c0 in range(0, nf, fc):
        fch = freqs[c0 : c0 + fc]
        with stage(stages, "pre"):
            h = filter_bank.bank(ref, fch, fs)
        with stage(stages, "fft"):
            y = scipy.signal.oaconvolve(rx[None, :], h, mode="full", axes=-1)
        with stage(stages, "post"):
            out[:, c0 : c0 + fc] = y[:, o0 : o1 + 1].T
    return out


@register(
    "filterbank-scipy",
    "filter bank + scipy.signal.oaconvolve; without lags: lag 0 only (accuracy only)",
    lag_search=True,
)
def filterbank_scipy(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    mem_budget_mb: float = 256.0,
    lags: tuple[int, int] | None = None,
) -> Result:
    """Peak of the filter-bank CAF computed with scipy.signal.oaconvolve.

    Run through ``cafest.estimate("filterbank-scipy", ref, rx, grid, ...)``. Without `lags` only lag 0 is computed (an
    accuracy reference, not a fast path).

    Parameters
    ----------
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. Default: 256.0.
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.

    Returns
    -------
    Result
        `caf`: the CAF on the grid. diagnostics: empty.

    Examples
    --------
    >>> cafest.estimate("filterbank-scipy", ref, rx, grid).f_hat
    """
    freqs = grid.freqs()
    if lags is not None:
        caf2d = caf_filterbank_scipy(ref, rx, freqs, grid.fs, lags, mem_budget_mb, stages)
        with stages("post"):
            i, j = argmax_abs_2d(caf2d)
        return Result(float(freqs[j]), lags[0] + i, {}, caf2d)
    caf2d = caf_filterbank_scipy(ref, rx, freqs, grid.fs, (0, 0), mem_budget_mb, stages)
    with stages("post"):
        caf = caf2d[0]
        k = argmax_abs(caf)
    return Result(float(freqs[k]), None, {}, caf)

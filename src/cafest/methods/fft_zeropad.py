"""fft-zeropad: FFT of the product with zero padding to a bin spacing df."""

from __future__ import annotations

import numpy as np
import scipy.fft

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec
from ..core.lags import lag_products, lags_per_chunk
from ..core.peak import argmax_abs, argmax_abs_2d


@register(
    "fft-zeropad",
    "FFT with zero padding to bin spacing df (with lags: one nfft = fs/df FFT per lag, naive baseline)",
    lag_search=True,
)
def fft_zeropad(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
) -> Result:
    """Peak of the FFT zero padded to fs/df points.

    Run through ``cafest.estimate("fft-zeropad", ref, rx, grid, ...)``. With `lags`, one FFT per lag.

    Parameters
    ----------
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. Default: 256.0.

    Returns
    -------
    Result
        `caf`: the CAF on the grid. diagnostics: nfft (with `lags` also lags_per_chunk).

    Raises
    ------
    ValueError
        If fs/df is not an integer, f_min is not a multiple of df, or len(ref) > fs/df.

    Examples
    --------
    >>> cafest.estimate("fft-zeropad", ref, rx, grid).f_hat
    """
    n = ref.shape[0]
    nfft = grid.nfft
    if n > nfft:
        raise ValueError(f"signal length {n} exceeds fs/df = {nfft}: padding cannot reach the requested step")
    if lags is not None:
        lo, hi = lags
        idx = grid.bin_indices()
        caf = np.empty((hi - lo + 1, idx.shape[0]), dtype=np.complex128)
        step = lags_per_chunk(nfft, mem_budget_mb)
        for c0 in range(lo, hi + 1, step):
            c1 = min(hi, c0 + step - 1)
            with stages("pre"):
                p = lag_products(ref, rx, (c0, c1))
            with stages("fft"):
                spec = scipy.fft.fft(p, n=nfft, axis=1)
            with stages("post"):
                caf[c0 - lo : c1 - lo + 1] = spec[:, idx]
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(grid.freqs()[j]), lo + i, {"nfft": nfft, "lags_per_chunk": step}, caf)
    with stages("pre"):
        p = rx * np.conj(ref)  # A(f) = sum_k rx[k] conj(ref[k]) exp(-j 2 pi f k / fs)
    with stages("fft"):
        spec = scipy.fft.fft(p, n=nfft)
    with stages("post"):
        caf = spec[grid.bin_indices()]
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {"nfft": nfft}, caf)

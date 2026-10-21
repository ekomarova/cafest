"""fft-zeropad: FFT of the product with zero padding to a bin spacing df (library FFT through the backend)."""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import LIBRARY, Result, register
from ..core.peak import argmax_abs, argmax_abs_2d
from . import common


@register("fft-zeropad", LIBRARY, "FFT with zero padding to bin spacing df (mode B: one nfft = fs/df FFT per lag, naive baseline)",
          modes=("A", "B"))
def fft_zeropad(s1, s2, grid, *, stages, lags=None, mem_budget_mb=256.0, **_):
    n = s1.shape[0]
    nfft = grid.nfft
    if n > nfft:
        raise ValueError(f"signal length {n} exceeds fs/df = {nfft}: padding cannot reach the requested step")
    if lags is not None:
        lo, hi = lags
        idx = grid.bin_indices()
        caf = np.empty((hi - lo + 1, idx.shape[0]), dtype=backend.DTYPE)
        step = common.lags_per_chunk(nfft, mem_budget_mb)
        for c0 in range(lo, hi + 1, step):
            c1 = min(hi, c0 + step - 1)
            with stages("pre"):
                p = common.lag_products(s1, s2, (c0, c1))
            with stages("fft"):
                spec = backend.fft(p, n=nfft, axis=1)
            with stages("post"):
                caf[c0 - lo : c1 - lo + 1] = spec[:, idx]
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(grid.freqs()[j]), float(lo + i), {"nfft": nfft, "lags_per_chunk": step}, caf)
    with stages("pre"):
        p = s2 * np.conj(s1)                    # A(f) = sum_k s2[k] conj(s1[k]) exp(-j 2 pi f k / fs)
    with stages("fft"):
        spec = backend.fft(p, n=nfft)
    with stages("post"):
        caf = spec[grid.bin_indices()]
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {"nfft": nfft}, caf)

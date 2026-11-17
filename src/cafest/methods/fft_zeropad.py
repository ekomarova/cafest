"""fft-zeropad: FFT of the product with zero padding to a bin spacing df (library FFT through the backend)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import backend
from ..core.api import KNOWN_DELAY, LIBRARY, UNKNOWN_DELAY, Result, Stages, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs, argmax_abs_2d
from . import common


@register(
    "fft-zeropad",
    LIBRARY,
    "FFT with zero padding to bin spacing df (unknown_delay mode: one nfft = fs/df FFT per lag, naive baseline)",
    modes=(KNOWN_DELAY, UNKNOWN_DELAY),
)
def fft_zeropad(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
    **_: Any,
) -> Result:
    """Peak of the FFT zero padded to fs/df points (unknown_delay mode: one FFT per lag)."""
    n = ref.shape[0]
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
                p = common.lag_products(ref, rx, (c0, c1))
            with stages("fft"):
                spec = backend.fft(p, n=nfft, axis=1)
            with stages("post"):
                caf[c0 - lo : c1 - lo + 1] = spec[:, idx]
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(grid.freqs()[j]), float(lo + i), {"nfft": nfft, "lags_per_chunk": step}, caf)
    with stages("pre"):
        p = rx * np.conj(ref)  # A(f) = sum_k rx[k] conj(ref[k]) exp(-j 2 pi f k / fs)
    with stages("fft"):
        spec = backend.fft(p, n=nfft)
    with stages("post"):
        caf = spec[grid.bin_indices()]
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {"nfft": nfft}, caf)

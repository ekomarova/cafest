"""fft-zeropad: FFT of the product with zero padding to a bin spacing df (library FFT through the backend)."""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import LIBRARY, Result, register
from ..core.peak import argmax_abs


@register("fft-zeropad", LIBRARY, "FFT with zero padding to bin spacing df")
def fft_zeropad(s1, s2, grid, *, stages, **_):
    n = s1.shape[0]
    nfft = grid.nfft
    if n > nfft:
        raise ValueError(f"signal length {n} exceeds fs/df = {nfft}: padding cannot reach the requested step")
    with stages("pre"):
        p = s2 * np.conj(s1)                    # A(f) = sum_k s2[k] conj(s1[k]) exp(-j 2 pi f k / fs)
    with stages("fft"):
        spec = backend.fft(p, n=nfft)
    with stages("post"):
        caf = spec[grid.bin_indices()]
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {"nfft": nfft}, caf)

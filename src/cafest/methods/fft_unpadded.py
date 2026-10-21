"""fft-unpadded: spectrum of the product rx * conj(ref), computed without zero padding.

The product is first summed over consecutive blocks of K samples (K = 1: no summing), which shortens it to N // K points
and averages the noise; its FFT then has bins of width fs / N (for K = 1). The FFT is a library call,
the block sum is written here. The frequency resolution is coarse, so this method is the starting point for
the refinement methods.
"""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import LIBRARY, Result, register
from ..core.grid import coarse_freqs


def fft_unpadded_spectrum(s1, s2, fs, k, stages):
    """Full spectrum of the K-window sums of s2*conj(s1) and its frequency axis (sampling rate fs/K)."""
    n = s1.shape[0] // k
    if n < 2:
        raise ValueError("K too large for the signal length")
    with stages("pre"):
        p = s2 * np.conj(s1)
        r = p[: n * k].reshape(n, k).sum(axis=1)          # sum inside each block of K
    with stages("fft"):
        spec = backend.fft(r)                              # length n, no zero padding
    return spec, coarse_freqs(n, fs / k)


@register("fft-unpadded", LIBRARY, "FFT without zero padding, K-window averaging of the product")
def fft_unpadded(s1, s2, grid, *, stages, k=1, **_):
    spec, f = fft_unpadded_spectrum(s1, s2, grid.fs, int(k), stages)
    with stages("post"):
        inband = np.flatnonzero((f >= grid.f_min - 1e-9) & (f <= grid.f_max + 1e-9))
        if inband.size == 0:
            raise ValueError("no FFT bin inside [f_min, f_max]")
        j = inband[int(np.argmax(np.abs(spec[inband])))]
    return Result(float(f[j]), None, {"bin_hz": grid.fs / (k * spec.shape[0]), "freqs": f[inband], "K": int(k)}, spec[inband])

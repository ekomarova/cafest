"""Reference for the block-decimated CAF (block-decim), straight from the definition (plain NumPy, no cafest imports).

r_n[k] = rx[k + n] conj(ref[k]) (rx zero-extended), blocks of d samples are summed with a rectangular window,
rn[l] = sum_{j<d} r_n[l d + j], l = 0..L-1, L = floor(M / d); A_d(n, f) = sum_l rn[l] exp(-2 pi j f l d / fs).
For d = 1 this is the exact CAF.
"""

from __future__ import annotations

import numpy as np


def caf_decimated_ref(
    ref: np.ndarray, rx: np.ndarray, freqs: np.ndarray, fs: float, d: int, lags: tuple[int, int]
) -> np.ndarray:
    """Block-decimated CAF, shape (n_lags, F), with plain loops over the lags (see the module docstring)."""
    ref = np.asarray(ref, dtype=complex)
    rx = np.asarray(rx, dtype=complex)
    m, nx = len(ref), len(rx)
    n_blocks = m // d
    freqs = np.asarray(freqs, dtype=float)
    out = np.empty((lags[1] - lags[0] + 1, len(freqs)), dtype=complex)
    k = np.arange(m)
    w = np.exp(-2j * np.pi * np.outer(freqs, np.arange(n_blocks) * d) / fs)  # (F, L)
    for i, lag in enumerate(range(lags[0], lags[1] + 1)):
        idx = k + lag
        valid = (idx >= 0) & (idx < nx)
        r = np.zeros(m, complex)
        r[valid] = rx[idx[valid]] * np.conj(ref[valid])
        rn = r[: n_blocks * d].reshape(n_blocks, d).sum(axis=1)
        out[i] = w @ rn
    return out

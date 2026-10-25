"""Slow independent references written straight from the definitions (plain NumPy, no cafest imports)."""

from __future__ import annotations

import numpy as np


def dft_direct(x: np.ndarray) -> np.ndarray:
    """O(N^2) DFT: X[m] = sum_k x[k] exp(-2 pi j k m / N)."""
    n = len(x)
    k = np.arange(n)
    w = np.exp(-2j * np.pi * np.outer(k, k) / n)
    return w @ np.asarray(x, dtype=complex)


def idft_direct(x: np.ndarray) -> np.ndarray:
    """O(N^2) inverse DFT with the 1/N factor: x[k] = (1/N) sum_m X[m] exp(+2 pi j k m / N)."""
    n = len(x)
    k = np.arange(n)
    w = np.exp(2j * np.pi * np.outer(k, k) / n)
    return (w @ np.asarray(x, dtype=complex)) / n


def caf_direct(ref: np.ndarray, rx: np.ndarray, freqs: np.ndarray, fs: float, lag: int = 0) -> np.ndarray:
    """A(lag, f) = sum_k rx[k+lag] conj(ref[k]) exp(-2 pi j f k / fs), k over the overlap of the two signals."""
    ref = np.asarray(ref, dtype=complex)
    rx = np.asarray(rx, dtype=complex)
    n = len(ref)
    k = np.arange(n)
    valid = (k + lag >= 0) & (k + lag < len(rx))
    k = k[valid]
    p = rx[k + lag] * np.conj(ref[k])
    w = np.exp(-2j * np.pi * np.outer(freqs, k) / fs)
    return w @ p

"""Independent slow references for the filter-bank CAF (plain NumPy, np.fft only, no cafest imports).

Convention: A(tau, f) = sum_k rx[k+tau] conj(ref[k]) exp(-2 pi j f k / fs),  rx zero-extended outside [0, Nx).
Filter bank: g_f[k] = conj(ref[k]) exp(-2 pi j f k / fs); impulse response h_f[j] = g_f[M-1-j];
A(tau, f) = (rx * h_f)[tau + M - 1]  (full linear convolution).
"""

from __future__ import annotations

import numpy as np


def bank_ref(ref: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """(F, M) impulse responses h_f[j] = g_f[M-1-j]; no phase reduction (plain exp)."""
    ref = np.asarray(ref, dtype=complex)
    m = len(ref)
    k = np.arange(m)
    g = np.conj(ref)[None, :] * np.exp(-2j * np.pi * np.outer(freqs, k) / fs)
    return g[:, ::-1]


def linear_conv_direct(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """O(N*M) linear convolution by the definition (np.convolve on complex input is also direct)."""
    return np.convolve(np.asarray(x, dtype=complex), np.asarray(h, dtype=complex), mode="full")


def overlap_save_ref(x: np.ndarray, h: np.ndarray, nfft: int) -> np.ndarray:
    """Standard overlap-save written with explicit loops: full linear convolution of x and h.

    Sections of length nfft overlap by M-1; the FIRST M-1 outputs of every circular convolution are discarded.
    """
    x = np.asarray(x, dtype=complex)
    h = np.asarray(h, dtype=complex)
    m = len(h)
    assert nfft >= m
    step = nfft - m + 1
    n_out = len(x) + m - 1
    xp = np.concatenate([np.zeros(m - 1, dtype=complex), x, np.zeros(nfft + step, dtype=complex)])
    hf = np.fft.fft(h, nfft)
    out = np.zeros(((n_out + step - 1) // step) * step, dtype=complex)
    for b in range((n_out + step - 1) // step):
        sec = xp[b * step : b * step + nfft]
        z = np.fft.ifft(np.fft.fft(sec) * hf)
        out[b * step : (b + 1) * step] = z[m - 1 :]
    return out[:n_out]


def caf_bank_ref(ref: np.ndarray, rx: np.ndarray, freqs: np.ndarray, fs: float, lags: tuple[int, int]) -> np.ndarray:
    """(len(lags), F) CAF via the filter bank and np.convolve."""
    h = bank_ref(ref, freqs, fs)
    m = len(ref)
    out = np.empty((len(lags), len(freqs)), dtype=complex)
    for i in range(len(freqs)):
        y = linear_conv_direct(rx, h[i])
        out[:, i] = y[np.asarray(lags) + m - 1]
    return out

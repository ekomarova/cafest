"""Test helpers around the independent Spectrum library: test tones, its MUSIC and minimum-variance spectra, peaks.

Frequencies are in cycles/sample (fs = 1). Spectrum is a dev dependency, imported inside the functions that need it.
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")  # Spectrum prints numpy deprecation warnings that are not about our code
NFFT = 32768  # cell = 1/NFFT cycles/sample = 0.0156 bins of 1/N for N = 512


def tones(n: int, freqs: tuple[float, ...], snr_db: float, seed: int) -> np.ndarray:
    """Sum of complex tones with random phases plus complex white noise at the given SNR per tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = sum(np.exp(2j * np.pi * (f * t + rng.uniform(0, 1))) for f in freqs)
    var = 10 ** (-snr_db / 10)
    return x + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(var / 2)


def spectrum_music(x: np.ndarray, p: int, nsig: int) -> tuple[np.ndarray, np.ndarray]:
    """MUSIC pseudo-spectrum of Spectrum and its frequency axis.

    The non-negative half of Spectrum's axis is shifted by one bin (DC is missing), so the effective axis is returned.
    """
    from spectrum import music

    psd, _ = music(x, p, NSIG=nsig, NFFT=NFFT)
    i = np.arange(NFFT)
    f = np.where(i < NFFT // 2, i / NFFT - 0.5, (i - NFFT // 2 + 1) / NFFT)
    return f, psd


def spectrum_minvar(x: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-variance (Capon) spectrum of Spectrum and its frequency axis."""
    from spectrum import minvar

    psd, _, _ = minvar(x, p, NFFT=NFFT)
    return np.fft.fftfreq(NFFT), psd


def fb_covariance(x: np.ndarray, p: int) -> np.ndarray:
    """The forward-backward data matrix used inside Spectrum.eigen (same logic), returned as FB^H FB / rows."""
    n = len(x)
    npr = min(n - p, 100)
    fb = np.zeros((2 * npr, p), dtype=complex)
    for i in range(npr):
        for k in range(p):
            fb[i, k] = x[i - k + p - 1]
            fb[i + npr, k] = np.conj(x[i + k + 1])
    return fb.conj().T @ fb / (2 * npr)


def peaks(f: np.ndarray, s: np.ndarray, count: int = 1) -> list[float]:
    """Frequencies of the `count` highest peaks of s, at least 0.02 cycles/sample apart, sorted."""
    idx = np.argsort(s)[::-1]
    out: list[float] = []
    for i in idx:
        if all(abs(f[i] - o) > 0.02 for o in out):
            out.append(f[i])
        if len(out) == count:
            break
    return sorted(out)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two spectra after scaling each to its maximum."""
    a = a / a.max()
    b = b / b.max()
    return float(np.corrcoef(a, b)[0, 1])

"""Shared pieces of the parametric / subspace refinement methods capon-burg (Capon) and music (MUSIC).

Own logic on top of the library FFT, SVD, eigen-decomposition and linear solve.
Sign convention: e(f) = [exp(j 2 pi f i / fs)]_{i=0..p-1}, R[i, j] = r[i - j], r[l] = (1/N) sum_n x[n+l] conj(x[n]);
a tone exp(j w n) gives R = a a^H with a = e(w/2pi*fs), so the pseudo-spectra peak at +shift.
"""

from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.linalg


def acm_sample(x: np.ndarray, p: int) -> np.ndarray:
    """Biased sample autocorrelation r[0..p-1] (the matrix built from it is Hermitian positive semi-definite)."""
    n = x.shape[0]
    if not 1 <= p <= n:
        raise ValueError("order must satisfy 1 <= p <= len(x)")
    nfft = scipy.fft.next_fast_len(n + p, real=False)
    xf = scipy.fft.fft(x, n=nfft)
    c = scipy.fft.ifft(xf * np.conj(xf))  # c[l] = sum_n x[n+l] conj(x[n]) (circular, padded: no wrap for l < p)
    return c[:p] / n


def toeplitz_hermitian(r: np.ndarray) -> np.ndarray:
    """R[i, j] = r[i - j] with r[-l] = conj(r[l])."""
    p = r.shape[0]
    d = np.arange(p)[:, None] - np.arange(p)[None, :]
    return np.where(d >= 0, r[np.abs(d)], np.conj(r[np.abs(d)]))


def steering(freqs: np.ndarray, p: int, fs: float) -> np.ndarray:
    """E[i, m] = exp(j 2 pi f_m i / fs), shape (p, F)."""
    i = np.arange(p, dtype=np.float64)[:, None]
    return np.exp(2j * np.pi * (i * freqs[None, :]) / fs)


# ------------------------------------------------------------------ Capon (minimum variance)
def capon_pseudospectrum(cov: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """P(f) = 1 / (e^H(f) R^{-1} e(f)) for the covariance matrix `cov` = R, via one linear solve for all
    frequencies (no explicit inverse)."""
    e = steering(freqs, cov.shape[0], fs)
    y = scipy.linalg.solve(cov, e, assume_a="gen")  # R^{-1} e(f) for every f
    den = np.sum(np.conj(e) * y, axis=0).real
    return 1.0 / den


def burg(x: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    """Complex Burg recursion: AR polynomial a[0..order] (a[0] = 1) and the final prediction-error power."""
    x = np.asarray(x, dtype=np.complex128)
    a = np.array([1.0 + 0j])
    p_err = float(np.mean(np.abs(x) ** 2))
    ef, eb = x[1:].copy(), x[:-1].copy()
    for _ in range(order):
        num = np.sum(ef * np.conj(eb))
        den = np.sum(np.abs(ef) ** 2 + np.abs(eb) ** 2)
        k = -2.0 * num / den
        a = np.concatenate([a, [0.0]])
        a = a + k * np.conj(a[::-1])
        ef, eb = (ef + k * eb)[1:], (eb + np.conj(k) * ef)[:-1]
        p_err *= 1.0 - abs(k) ** 2
    return a, p_err


def capon_from_burg(a: np.ndarray, p_err: float, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Minimum-variance spectrum from AR parameters (Musicus 1985 [9]): 1 / (psi0 + 2 Re sum_k psi_k e^{-j 2 pi f k /
    fs})."""
    m = a.shape[0]
    psi = np.empty(m, dtype=np.complex128)
    for k in range(m):
        i = np.arange(m - k)
        psi[k] = np.sum((m - k - 2 * i) * np.conj(a[i]) * a[i + k]) / p_err
    k = np.arange(1, m, dtype=np.float64)
    e = np.exp(-2j * np.pi * (freqs[:, None] * k[None, :]) / fs)  # (F, m-1)
    s = psi[0].real + 2.0 * (e @ psi[1:, None])[:, 0].real
    return 1.0 / s


# ------------------------------------------------------------------ MUSIC
def signal_dimension(sigma: np.ndarray, q: float) -> int:
    """Threshold c = s_min + (s_max - s_min) q; the signal subspace has as many components as singular values >= c."""
    c = sigma[-1] + (sigma[0] - sigma[-1]) * q
    return max(1, int(np.sum(sigma >= c)))


def noise_subspace(
    cov: np.ndarray, q: float = 0.3, nsig: int | None = None, driver: str = "svd"
) -> tuple[np.ndarray, np.ndarray, int]:
    """Noise eigenvectors (columns) of the Hermitian PSD matrix `cov`, singular/eigen values (descending), signal
    dimension."""
    if driver == "svd":
        u, s, _ = scipy.linalg.svd(
            cov, full_matrices=True, lapack_driver="gesvd"
        )  # cov = U S V^H, U = V for Hermitian PSD
        vecs = u
    elif driver == "eigh":
        w, v = scipy.linalg.eigh(cov)
        s, vecs = w[::-1], v[:, ::-1]
    else:
        raise ValueError("driver must be 'svd' or 'eigh'")
    m = nsig if nsig is not None else signal_dimension(s, q)
    if not 1 <= m < cov.shape[0]:
        raise ValueError("signal dimension must satisfy 1 <= nsig < order")
    return vecs[:, m:], s, m


def music_pseudospectrum(noise: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """S(f) = 1 / sum_m |e^H(f) v_m|^2 over the noise eigenvectors."""
    e = steering(freqs, noise.shape[0], fs)
    proj = np.conj(noise.T) @ e  # (p - M, F)
    return 1.0 / np.sum(np.abs(proj) ** 2, axis=0)

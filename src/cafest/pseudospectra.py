"""Shared pieces of the parametric / subspace refinement methods capon-burg (Capon) and music (MUSIC).

Sign convention: e(f) = [exp(j 2 pi f i / fs)]_{i=0..p-1}, R[i, j] = r[i - j], r[l] = (1/N) sum_n x[n+l] conj(x[n]);
a tone exp(j w n) gives R = a a^H with a = e(w/2pi*fs), so the pseudo-spectra peak at +shift.
"""

from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.linalg


def check_order(p: int, n: int) -> None:
    """Raise ValueError unless 1 <= p <= n: a p x p matrix needs p samples of the signal of length n."""
    if not 1 <= p <= n:
        raise ValueError(f"order must satisfy 1 <= p <= len(x), got p={p}, len(x)={n}")


def acm_sample(x: np.ndarray, p: int) -> np.ndarray:
    """Biased sample autocorrelation r[0..p-1] (the matrix built from it is Hermitian positive semi-definite)."""
    n = x.shape[0]
    check_order(p, n)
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


# Ridge (relative to the signal energy) for when the plain Burg fit breaks down: a noise-free tone is predicted
# exactly, so the error power is 0 or rounding noise and the Capon spectrum divides by it. Spectrum's arburg has the
# same limit. The value 1e-8 was found by trying 1e-6..1e-13 (peak height error below 2e-4), it is not derived.
BURG_FALLBACK_RIDGE = 1e-8


def burg(x: np.ndarray, order: int, ridge: float = 0.0) -> tuple[np.ndarray, float]:
    """Complex Burg recursion: AR polynomial a[0..order] (a[0] = 1) and the final prediction-error power.

    With the default `ridge` = 0 this is the plain recursion (the same fit as the Spectrum library's arburg). A
    positive `ridge` (relative to the signal energy) is added to the denominator of every reflection coefficient, so
    that a noise-free tone gives a small positive error power instead of 0; it also changes noisy fits slightly.

    Raises ValueError for a negative `ridge` or an `order` outside 0 <= order < len(x): every stage of the recursion
    consumes one sample of the error sequences, and without it the reflection coefficient would be 0/0.
    """
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")
    x = np.asarray(x, dtype=np.complex128)
    if not 0 <= order < x.shape[0]:
        raise ValueError(f"order must satisfy 0 <= order < len(x), got order={order}, len(x)={x.shape[0]}")
    a = np.array([1.0 + 0j])
    p_err = float(np.mean(np.abs(x) ** 2))
    ef, eb = x[1:].copy(), x[:-1].copy()
    lam = ridge * float(np.sum(np.abs(ef) ** 2 + np.abs(eb) ** 2))
    for _ in range(order):
        num = np.sum(ef * np.conj(eb))
        den = np.sum(np.abs(ef) ** 2 + np.abs(eb) ** 2) + lam
        k = -2.0 * num / den
        a = np.concatenate([a, [0.0]])
        a = a + k * np.conj(a[::-1])
        ef, eb = (ef + k * eb)[1:], (eb + np.conj(k) * ef)[:-1]
        p_err *= 1.0 - abs(k) ** 2
    return a, p_err


def capon_from_burg(a: np.ndarray, p_err: float, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Minimum-variance spectrum from AR parameters (Musicus 1985): 1 / (psi0 + 2 Re sum_k psi_k e^{-j 2 pi f k /
    fs})."""
    m = a.shape[0]
    psi = np.empty(m, dtype=np.complex128)
    for k in range(m):
        i = np.arange(m - k)
        psi[k] = np.sum((m - k - 2 * i) * np.conj(a[i]) * a[i + k]) / p_err
    lags = np.arange(1, m, dtype=np.float64)
    e = np.exp(-2j * np.pi * (freqs[:, None] * lags[None, :]) / fs)  # (F, m-1)
    s = psi[0].real + 2.0 * (e @ psi[1:, None])[:, 0].real
    return 1.0 / s


def capon_burg_pseudospectrum(x: np.ndarray, p: int, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Capon spectrum from a Burg AR fit of order p - 1 (matrix size p), evaluated at `freqs` (Hz).

    The fit is the plain Burg recursion, the same as Spectrum's (agreement to rounding). Only if it breaks down (error
    power not positive, or the spectrum not finite and positive) is it repeated with BURG_FALLBACK_RIDGE. There is no
    switching threshold: at very high SNR the plain spectrum values are limited by rounding, the peak position is not.
    Raises ValueError unless 1 <= p <= len(x).
    """
    check_order(p, x.shape[0])
    with np.errstate(all="ignore"):  # a failed plain fit is detected below, not through warnings
        a, p_err = burg(x, p - 1)
        if p_err > 0.0:
            pk = capon_from_burg(a, p_err, freqs, fs)
            if np.all(np.isfinite(pk)) and np.all(pk > 0.0):
                return pk
    a, p_err = burg(x, p - 1, BURG_FALLBACK_RIDGE)
    return capon_from_burg(a, p_err, freqs, fs)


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
        raise ValueError(f"driver must be 'svd' or 'eigh', got {driver!r}")
    m = nsig if nsig is not None else signal_dimension(s, q)
    if not 1 <= m < cov.shape[0]:
        raise ValueError(f"signal dimension must satisfy 1 <= nsig < order, got nsig={m}, order={cov.shape[0]}")
    return vecs[:, m:], s, m


def music_pseudospectrum(noise: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """S(f) = 1 / sum_m |e^H(f) v_m|^2 over the noise eigenvectors."""
    e = steering(freqs, noise.shape[0], fs)
    proj = np.conj(noise.T) @ e  # (p - M, F)
    return 1.0 / np.sum(np.abs(proj) ** 2, axis=0)

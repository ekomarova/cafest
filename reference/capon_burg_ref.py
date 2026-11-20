"""Independent slow reference for capon-burg (plain NumPy, no cafest imports).

Convention: forward prediction error e[n] = sum_i a[i] x[n-i], a[0] = 1; the covariance R[i, j] = r[i - j],
r[-l] = conj(r[l]), has the Yule-Walker property sum_i a[i] r[l - i] = p_err * [l == 0] for l = 0..m-1; the Capon
spectrum is 1 / (e^H R^-1 e) with e = [exp(2 pi j f i / fs)].
"""

from __future__ import annotations

import numpy as np


def burg_loops(x: np.ndarray, order: int, ridge: float = 0.0) -> tuple[np.ndarray, float]:
    """Burg recursion on the forward / backward errors with explicit sample loops; `ridge` is relative to the
    energy of the first stage and is added to every denominator."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    a = [1.0 + 0j]
    p_err = float(sum(abs(v) ** 2 for v in x) / n)
    ef = [x[t] for t in range(1, n)]
    eb = [x[t] for t in range(n - 1)]
    lam = ridge * sum(abs(f) ** 2 + abs(b) ** 2 for f, b in zip(ef, eb, strict=True))
    for _ in range(order):
        num = sum(f * np.conj(b) for f, b in zip(ef, eb, strict=True))
        den = sum(abs(f) ** 2 + abs(b) ** 2 for f, b in zip(ef, eb, strict=True)) + lam
        k = -2.0 * num / den
        padded = [*a, 0.0 + 0j]
        a = [padded[i] + k * np.conj(padded[len(padded) - 1 - i]) for i in range(len(padded))]
        ef, eb = (
            [f + k * b for f, b in zip(ef, eb, strict=True)][1:],
            [b + np.conj(k) * f for f, b in zip(ef, eb, strict=True)][:-1],
        )
        p_err *= 1.0 - abs(k) ** 2
    return np.array(a), p_err


def ar_covariance(a: np.ndarray, p_err: float) -> np.ndarray:
    """The m x m Hermitian Toeplitz matrix whose Yule-Walker equations are solved by (a, p_err): solved as a real
    linear system in (Re r[0], Re r[l], Im r[l] for l = 1..m-1)."""
    m = len(a)

    def r_of(u: np.ndarray) -> np.ndarray:
        r = np.zeros(m, dtype=complex)
        r[0] = u[0]
        for lag in range(1, m):
            r[lag] = u[2 * lag - 1] + 1j * u[2 * lag]
        return r

    def residual(u: np.ndarray) -> np.ndarray:
        r = r_of(u)
        out = []
        for lag in range(m):
            t = sum(a[i] * (r[lag - i] if lag - i >= 0 else np.conj(r[i - lag])) for i in range(m))
            out += [t.real - (p_err if lag == 0 else 0.0), t.imag]
        return np.array(out)

    b = -residual(np.zeros(2 * m - 1))
    cols = [residual(e) + b for e in np.eye(2 * m - 1)]
    u, *_ = np.linalg.lstsq(np.stack(cols, axis=1), b, rcond=None)
    r = r_of(u)
    return np.array([[r[i - j] if i >= j else np.conj(r[j - i]) for j in range(m)] for i in range(m)])


def capon_burg_ref(x: np.ndarray, order: int, freqs: np.ndarray, fs: float, ridge: float = 0.0) -> np.ndarray:
    """Capon spectrum of the covariance implied by the Burg AR fit of order `order - 1` (matrix size `order`), with
    an explicit matrix inverse and one frequency at a time."""
    a, p_err = burg_loops(x, order - 1, ridge)
    inv = np.linalg.inv(ar_covariance(a, p_err))
    out = np.empty(len(freqs))
    for j, f in enumerate(freqs):
        e = np.exp(2j * np.pi * f * np.arange(order) / fs)
        out[j] = 1.0 / np.real(np.conj(e) @ inv @ e)
    return out

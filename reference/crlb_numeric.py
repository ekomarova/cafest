"""Numerical Fisher matrix and Cramer-Rao bounds, used by the tests to check the closed forms in cafest.crlb.

Fisher information of a complex Gaussian with known covariance:
    J_ij = (2 / sigma^2) Re{ (d mu / d theta_i)^H (d mu / d theta_j) }   (summed over samples and channels).
The bound on theta_i is [J^-1]_ii.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.linalg


def fim(derivs: list[np.ndarray], sigma2: np.ndarray | float) -> np.ndarray:
    """Fisher matrix from derivatives d mu / d theta_i, each of shape (channels, n) (or (n,)), noise var per channel."""
    d = [np.atleast_2d(np.asarray(x, dtype=np.complex128)) for x in derivs]
    ch = d[0].shape[0]
    s2 = np.broadcast_to(np.asarray(sigma2, dtype=np.float64), (ch,))
    w = (1.0 / np.sqrt(s2))[:, None]
    dw = np.stack([(x * w).ravel() for x in d])  # (p, ch*n)
    return 2.0 * (dw.conj() @ dw.T).real


def bound(j: np.ndarray, idx: int = 0) -> float:
    """[J^-1]_{idx,idx} via a linear solve (no explicit inverse)."""
    e = np.zeros((j.shape[0], 1))
    e[idx, 0] = 1.0
    return float(scipy.linalg.solve(j, e, assume_a="gen")[idx, 0].real)


def crlb_a_numeric(
    template: np.ndarray,
    sigma2: float,
    amplitude: float = 1.0,
    omega: float = 0.0,
    phi: float = 0.0,
    extra: list[np.ndarray] | None = None,
    with_amplitude: bool = True,
) -> float:
    """Known clean reference: var(omega) [rad^2/sample^2] for mu[n] = a template[n] exp(j(omega n + phi)).

    Nuisance parameters: phi, a, `extra`.
    """
    n = np.arange(template.shape[0], dtype=np.float64)
    mu = amplitude * template * np.exp(1j * (omega * n + phi))
    d = [1j * n * mu, 1j * mu]
    if with_amplitude:
        d.append(mu / amplitude)
    if extra:
        d += [e * np.exp(1j * (omega * n + phi)) * amplitude for e in extra]
    return bound(fim(d, sigma2), 0)


def delay_derivative(make_template: Callable[[float], np.ndarray], delay: float, h: float = 1e-3) -> np.ndarray:
    """d template / d delay (per sample of delay) by a central difference of make_template(delay)."""
    return (make_template(delay + h) - make_template(delay - h)) / (2.0 * h)


def crlb_b_numeric(signal: np.ndarray, sigma2_1: float, sigma2_2: float, omega: float = 0.0, phi: float = 0.0) -> float:
    """Both channels noisy: the signal s[n] is an unknown complex nuisance vector (2N real parameters).

    x1 = s + w1, x2 = s exp(j(omega n + phi)) + w2.  Returns var(omega) [rad^2/sample^2].
    """
    n_s = signal.shape[0]
    n = np.arange(n_s, dtype=np.float64)
    ph = np.exp(1j * (omega * n + phi))
    mu2 = signal * ph
    d = [np.stack([np.zeros(n_s, complex), 1j * n * mu2]), np.stack([np.zeros(n_s, complex), 1j * mu2])]
    eye = np.eye(n_s, dtype=np.complex128)
    for k in range(n_s):  # d / d Re s[k]
        d.append(np.stack([eye[k], eye[k] * ph]))
    for k in range(n_s):  # d / d Im s[k]
        d.append(np.stack([1j * eye[k], 1j * eye[k] * ph]))
    return bound(fim(d, np.array([sigma2_1, sigma2_2])), 0)


def t_rms(envelope: np.ndarray, fs: float) -> float:
    """Root-mean-square duration (s) of |envelope|^2 about its centre of gravity."""
    power = np.abs(envelope) ** 2
    k = np.arange(envelope.shape[0], dtype=np.float64)
    centre = np.average(k, weights=power)
    return float(np.sqrt(np.average((k - centre) ** 2, weights=power)) / fs)


def tone_var_from_trms_hz2(t_rms_s: float, n: int, snr: float) -> float:
    """Known clean reference in the T_rms form: sigma_f^2 = 1 / (2 (2 pi)^2 T_rms^2 N SNR)  [Hz^2].

    Equals 6 fs^2/((2pi)^2 SNR N^3) for T_rms = N/(sqrt(12) fs).
    """
    return 1.0 / (2.0 * (2.0 * np.pi) ** 2 * t_rms_s**2 * n * snr)

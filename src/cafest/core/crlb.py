"""Cramer-Rao bounds for the frequency shift (all linear algebra through backend).

Model: x[n] = mu[n] + w[n], w ~ CN(0, sigma^2) with sigma^2 = E|w|^2 (real and imaginary parts sigma^2/2 each).
Fisher information of a complex Gaussian with known covariance:
    J_ij = (2 / sigma^2) Re{ (d mu / d theta_i)^H (d mu / d theta_j) }   (summed over samples and channels).
The bound on theta_i is [J^-1]_ii; for the frequency omega (rad/sample) sigma_f = sqrt([J^-1]_oo) * fs / (2 pi).

Scenarios:
  (a) reference clean and known, delay known, unknown phase (amplitude decouples):
        var(omega) = 6 / (SNR N (N^2 - 1)),   SNR = A^2 / sigma^2,  sigma^2 = E|w|^2.
      The constant is 6 for sigma^2 = E|w|^2 (it is 12 only if sigma^2 is the variance of ONE real component).
      Checked two ways: numeric Fisher matrix and Monte-Carlo (tests/test_crlb.py). The expression is the standard bound
      for a tone (Rife and Boorstyn 1974 [11], Kay 1993 [12], numbered as in docs/OVERVIEW.md); it was not checked
      against the original texts.
  (b) both channels noisy, signal unknown (deterministic nuisance vector, 2N real parameters):
        var(omega) = 6 / (SNR_det N (N^2 - 1)),   SNR_det = 1 / (1/SNR1 + 1/SNR2)
      (numeric Fisher matrix; for equal SNR in both channels the variance is twice that of (a)).
      The cross-term form with SNR_eff = 1 / (1/SNR1 + 1/SNR2 + 1/(SNR1 SNR2)) has an extra cross term; it equals the
      SNR of the product x2 conj(x1) (the CAF input) and is kept as a separate benchmark; its constant is fixed here
      by the limit SNR1 -> inf => (a); the form was not checked against a primary source.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import backend


def snr_lin(snr_db: float) -> float:
    """Linear power ratio for an SNR in dB."""
    return 10.0 ** (snr_db / 10.0)


# ---------------------------------------------------------------- closed forms
def tone_var_omega(n: int, snr: float) -> float:
    """Scenario (a): rad^2/sample^2, unknown phase; n samples, linear SNR = A^2 / E|w|^2."""
    return 6.0 / (snr * n * (n * n - 1.0))


def tone_std_hz(fs: float, n: int, snr_db: float) -> float:
    """Scenario (a) bound on the frequency standard deviation in Hz (fs in Hz, SNR in dB)."""
    return float(np.sqrt(tone_var_omega(n, snr_lin(snr_db))) * fs / (2.0 * np.pi))


def snr_det(snr1: float, snr2: float) -> float:
    """Effective SNR of the deterministic-unknown-signal bound (no cross term)."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2)


def snr_cross_term(snr1: float, snr2: float) -> float:
    """SNR_eff with the cross term 1/(SNR1 SNR2) (SNR of the product x2 conj(x1))."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2 + 1.0 / (snr1 * snr2))


def det_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Scenario (b), constant envelope: true CRB for a deterministic unknown signal (checked against the numeric
    FIM)."""
    return 6.0 / (snr_det(snr1, snr2) * n * (n * n - 1.0))


def cross_term_form_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Scenario (b), 'cross-term form' (cross-term SNR_eff): benchmark for the cross-correlation estimator, not the
    CRB."""
    return 6.0 / (snr_cross_term(snr1, snr2) * n * (n * n - 1.0))


def det_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Scenario (b) bound on the frequency standard deviation in Hz (fs in Hz, SNRs in dB)."""
    return float(np.sqrt(det_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db))) * fs / (2.0 * np.pi))


def cross_term_form_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Standard deviation in Hz of the scenario (b) cross-term form (fs in Hz, SNRs in dB)."""
    return float(np.sqrt(cross_term_form_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db))) * fs / (2.0 * np.pi))


def t_rms(envelope: np.ndarray, fs: float) -> float:
    """Root-mean-square duration (s) of |envelope|^2 about its centre of gravity, computed numerically."""
    p = np.abs(envelope) ** 2
    k = np.arange(envelope.shape[0], dtype=np.float64)
    c = np.sum(k * p) / np.sum(p)
    return float(np.sqrt(np.sum((k - c) ** 2 * p) / np.sum(p)) / fs)


def tone_var_from_trms_hz2(t_rms_s: float, n: int, snr: float) -> float:
    """Scenario (a) in the T_rms form: sigma_f^2 = 1 / (2 (2 pi)^2 T_rms^2 N SNR)  [Hz^2]; equals 6 fs^2/((2pi)^2 SNR
    N^3) for T_rms = N/(sqrt(12) fs)."""
    return 1.0 / (2.0 * (2.0 * np.pi) ** 2 * t_rms_s**2 * n * snr)


# ---------------------------------------------------------------- numerical Fisher matrix
def fim(derivs: list[np.ndarray], sigma2: np.ndarray | float) -> np.ndarray:
    """Fisher matrix from derivatives d mu / d theta_i, each of shape (channels, n) (or (n,)), noise var per channel."""
    d = [np.atleast_2d(np.asarray(x, dtype=np.complex128)) for x in derivs]
    ch = d[0].shape[0]
    s2 = np.broadcast_to(np.asarray(sigma2, dtype=np.float64), (ch,))
    w = (1.0 / np.sqrt(s2))[:, None]
    dw = np.stack([(x * w).ravel() for x in d])  # (p, ch*n)
    return 2.0 * backend.matmul(dw.conj(), dw.T).real


def bound(j: np.ndarray, idx: int = 0) -> float:
    """[J^-1]_{idx,idx} via a linear solve (no explicit inverse)."""
    e = np.zeros((j.shape[0], 1))
    e[idx, 0] = 1.0
    return float(backend.solve(j, e)[idx, 0].real)


def crlb_a_numeric(
    template: np.ndarray,
    sigma2: float,
    amplitude: float = 1.0,
    omega: float = 0.0,
    phi: float = 0.0,
    extra: list[np.ndarray] | None = None,
    with_amplitude: bool = True,
) -> float:
    """Scenario (a): var(omega) [rad^2/sample^2] for mu[n] = a template[n] exp(j(omega n + phi)); nuisance: phi, a,
    `extra`."""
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
    """Scenario (b): both channels noisy, the signal s[n] is an unknown complex nuisance vector (2N real parameters).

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


def omega_var_to_hz(var_omega: float, fs: float) -> float:
    """Convert a variance in rad^2/sample^2 to a standard deviation in Hz."""
    return float(np.sqrt(var_omega) * fs / (2.0 * np.pi))

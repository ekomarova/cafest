"""Cramer-Rao bounds for the frequency shift of a tone in complex Gaussian noise, sigma^2 = E|w|^2.

Scenario (a): clean known reference, known delay, unknown phase and amplitude:
    var(omega) = 6 / (SNR N (N^2 - 1)),   SNR = A^2 / sigma^2   [rad^2/sample^2].
  The constant is 6 for sigma^2 = E|w|^2 (it is 12 if sigma^2 is the variance of one real component).
Scenario (b): both signals noisy, the signal itself unknown: the same with SNR_det = 1 / (1/SNR1 + 1/SNR2), which gives
  twice the variance of (a) for equal SNR. The cross-term form uses SNR_eff = 1 / (1/SNR1 + 1/SNR2 + 1/(SNR1 SNR2)),
  the SNR of the product rx conj(ref); it is a benchmark for the cross-correlation estimator, not a bound.
The tone bound is the standard one (Rife and Boorstyn 1974, Kay 1993); the cross-term form is not from a primary
source. All closed forms are checked against a numerical Fisher matrix (reference/crlb_numeric.py) and Monte Carlo
(tests/test_crlb.py).
"""

from __future__ import annotations

import numpy as np


def snr_lin(snr_db: float) -> float:
    """Linear power ratio for an SNR in dB."""
    return 10.0 ** (snr_db / 10.0)


def omega_var_to_hz(var_omega: float, fs: float) -> float:
    """Convert a variance in rad^2/sample^2 to a standard deviation in Hz."""
    return float(np.sqrt(var_omega) * fs / (2.0 * np.pi))


def tone_var_omega(n: int, snr: float) -> float:
    """Scenario (a): rad^2/sample^2, unknown phase; n samples, linear SNR = A^2 / E|w|^2."""
    return 6.0 / (snr * n * (n * n - 1.0))


def tone_std_hz(fs: float, n: int, snr_db: float) -> float:
    """Scenario (a) bound on the frequency standard deviation in Hz (fs in Hz, SNR in dB)."""
    return omega_var_to_hz(tone_var_omega(n, snr_lin(snr_db)), fs)


def snr_det(snr1: float, snr2: float) -> float:
    """Effective SNR of the deterministic-unknown-signal bound (no cross term)."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2)


def snr_cross_term(snr1: float, snr2: float) -> float:
    """SNR_eff with the cross term 1/(SNR1 SNR2) (SNR of the product x2 conj(x1))."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2 + 1.0 / (snr1 * snr2))


def det_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Scenario (b), constant envelope: bound for a deterministic unknown signal, rad^2/sample^2."""
    return 6.0 / (snr_det(snr1, snr2) * n * (n * n - 1.0))


def cross_term_form_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Scenario (b), cross-term form: benchmark for the cross-correlation estimator, not the bound."""
    return 6.0 / (snr_cross_term(snr1, snr2) * n * (n * n - 1.0))


def det_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Scenario (b) bound on the frequency standard deviation in Hz (fs in Hz, SNRs in dB)."""
    return omega_var_to_hz(det_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db)), fs)


def cross_term_form_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Standard deviation in Hz of the scenario (b) cross-term form (fs in Hz, SNRs in dB)."""
    return omega_var_to_hz(cross_term_form_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db)), fs)

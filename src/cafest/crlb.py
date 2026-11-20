"""Cramer-Rao bounds for the frequency of a tone in complex Gaussian noise, sigma^2 = E|w|^2.

Clean known reference (only rx is noisy), known delay, unknown phase: var(omega) = 6 / (SNR N (N^2 - 1)) rad^2/sample^2,
with SNR = A^2 / sigma^2 (the constant is 12 if sigma^2 is the variance of one real component).
Both signals noisy, signal unknown: the same with SNR_det = 1 / (1/SNR1 + 1/SNR2), twice the variance for equal SNR.
The cross-term form, SNR_eff = 1 / (1/SNR1 + 1/SNR2 + 1/(SNR1 SNR2)) (the SNR of rx conj(ref)), is a benchmark for the
cross-correlation estimator, not a bound.
The closed forms are checked against reference/crlb_numeric.py and Monte Carlo (tests/test_crlb.py).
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
    """Known clean reference: variance in rad^2/sample^2, unknown phase; n samples, linear SNR = A^2 / E|w|^2."""
    return 6.0 / (snr * n * (n * n - 1.0))


def tone_std_hz(fs: float, n: int, snr_db: float) -> float:
    """Known clean reference: bound on the frequency standard deviation in Hz (fs in Hz, SNR in dB)."""
    return omega_var_to_hz(tone_var_omega(n, snr_lin(snr_db)), fs)


def snr_det(snr1: float, snr2: float) -> float:
    """Effective SNR of the deterministic-unknown-signal bound (no cross term)."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2)


def snr_cross_term(snr1: float, snr2: float) -> float:
    """SNR_eff with the cross term 1/(SNR1 SNR2) (SNR of the product x2 conj(x1))."""
    return 1.0 / (1.0 / snr1 + 1.0 / snr2 + 1.0 / (snr1 * snr2))


def det_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Both signals noisy, constant envelope: bound for a deterministic unknown signal, rad^2/sample^2."""
    return 6.0 / (snr_det(snr1, snr2) * n * (n * n - 1.0))


def cross_term_form_var_omega(n: int, snr1: float, snr2: float) -> float:
    """Both signals noisy, cross-term form: benchmark for the cross-correlation estimator, not the bound."""
    return 6.0 / (snr_cross_term(snr1, snr2) * n * (n * n - 1.0))


def det_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Both signals noisy: bound on the frequency standard deviation in Hz (fs in Hz, SNRs in dB)."""
    return omega_var_to_hz(det_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db)), fs)


def cross_term_form_std_hz(fs: float, n: int, snr1_db: float, snr2_db: float) -> float:
    """Standard deviation in Hz of the cross-term form for two noisy signals (fs in Hz, SNRs in dB)."""
    return omega_var_to_hz(cross_term_form_var_omega(n, snr_lin(snr1_db), snr_lin(snr2_db)), fs)

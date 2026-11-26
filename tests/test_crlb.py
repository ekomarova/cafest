"""Cramer-Rao bounds: closed forms, numeric Fisher matrix, limits, and Monte-Carlo efficiency of the estimator."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec, crlb
from cafest.signals import SignalSpec, generate
from reference import crlb_numeric

FS = 600e3
N = 64


def _msk(n=N, seed=1, **kw):
    return generate(SignalSpec(n=n, **kw), seed=seed).ref_clean


def test_scaling_with_snr_and_n():
    s10, s30 = crlb.tone_std_hz(FS, 5000, 10.0), crlb.tone_std_hz(FS, 5000, 30.0)
    assert s10 / s30 == pytest.approx(10.0, rel=1e-12)  # sigma ~ SNR^(-1/2)
    a, b = crlb.tone_std_hz(FS, 1000, 10.0), crlb.tone_std_hz(FS, 10000, 10.0)
    slope = np.log(b / a) / np.log(10.0)
    assert slope == pytest.approx(-1.5, abs=1e-5)  # sigma ~ N^(-3/2) at large N


def test_control_value_for_the_default_scale():
    # N = 10000, fs = 600 kHz, 10 dB: 0.0740 Hz with sigma^2 = E|w|^2. If sigma^2 were the variance of one real
    # component (constant 12 instead of 6), the same case would give about 0.1 Hz.
    s = crlb.tone_std_hz(FS, 10000, 10.0)
    assert s == pytest.approx(0.07397, abs=1e-5)
    # the value for the other noise-variance convention (constant 12)
    assert np.sqrt(2.0) * s == pytest.approx(0.1046, abs=1e-4)


def test_numeric_fim_equals_tone_formula_for_constant_envelope():
    for n in (16, 64, 200):
        for snr in (0.5, 10.0, 1000.0):
            num = crlb_numeric.crlb_a_numeric(_msk(n), sigma2=1.0 / snr)
            assert abs(num / crlb.tone_var_omega(n, snr) - 1.0) < 1e-6


def test_numeric_fim_for_varying_envelope_matches_weighted_formula():
    q = generate(SignalSpec(modulation="qam16", n=N), seed=2).ref_clean
    p, k = np.abs(q) ** 2, np.arange(N)
    expected = 0.1 / (2.0 * (np.sum(k**2 * p) - np.sum(k * p) ** 2 / np.sum(p)))
    assert crlb_numeric.crlb_a_numeric(q, 0.1) == pytest.approx(expected, rel=1e-9)


def test_t_rms_form_equals_closed_form():
    s = _msk(N)
    v_hz2 = crlb_numeric.tone_var_from_trms_hz2(crlb_numeric.t_rms(s, FS), N, 10.0)
    assert v_hz2 == pytest.approx(crlb.tone_var_omega(N, 10.0) * (FS / (2 * np.pi)) ** 2, rel=1e-12)


def test_unknown_amplitude_and_phase_do_not_change_the_bound_but_delay_does():
    s = _msk(N)
    a_full = crlb_numeric.crlb_a_numeric(s, 0.1)
    a_phase_only = crlb_numeric.crlb_a_numeric(s, 0.1, with_amplitude=False)
    assert a_full == pytest.approx(a_phase_only, rel=1e-12)  # amplitude decouples from omega

    def make(d):  # template at fractional delay
        return generate(SignalSpec(n=N, delay=d), seed=1).ref_clean

    dtau = crlb_numeric.delay_derivative(make, 0.0)
    joint = crlb_numeric.crlb_a_numeric(s, 0.1, extra=[dtau])
    assert joint >= a_full * (1 - 1e-12)  # extra nuisance parameter cannot lower the bound
    assert np.isfinite(joint)


def test_b_numeric_matches_deterministic_closed_form_and_limits():
    s = _msk(48)
    for r1, r2 in ((10.0, 10.0), (100.0, 3.0), (0.316, 0.316), (5.0, 50.0)):
        num = crlb_numeric.crlb_b_numeric(s, 1 / r1, 1 / r2)
        assert abs(num / crlb.det_var_omega(48, r1, r2) - 1.0) < 1e-9
    # SNR1 -> infinity gives the clean-reference case (both the numeric FIM and the closed forms)
    num = crlb_numeric.crlb_b_numeric(s, 1e-10, 0.1)
    assert abs(num / crlb.tone_var_omega(48, 10.0) - 1.0) < 1e-6
    assert abs(crlb.det_var_omega(48, 1e12, 10.0) / crlb.tone_var_omega(48, 10.0) - 1.0) < 1e-9
    assert abs(crlb.cross_term_form_var_omega(48, 1e12, 10.0) / crlb.tone_var_omega(48, 10.0) - 1.0) < 1e-9
    # equal SNR: an unknown signal doubles the variance
    assert crlb_numeric.crlb_b_numeric(s, 0.1, 0.1) / crlb.tone_var_omega(48, 10.0) == pytest.approx(2.0, rel=1e-9)


def test_cross_term_form_has_a_cross_term_and_is_looser_at_low_snr():
    r = 10 ** (-0.5)
    assert crlb.cross_term_form_var_omega(100, r, r) / crlb.det_var_omega(100, r, r) == pytest.approx(
        1 + 1 / (2 * r), rel=1e-12
    )
    assert crlb.cross_term_form_var_omega(100, 1000.0, 1000.0) / crlb.det_var_omega(
        100, 1000.0, 1000.0
    ) == pytest.approx(1.0005, rel=1e-9)


# ------------------------------------------------------------- Monte-Carlo efficiency (R = 2000)
def _mc_errors(n, snr_db, noisy, reps, seed=20210501):
    """Errors (Hz) of the ML-like estimator: parabolic-interp on a 0.01 Hz czt grid, random shift and delay."""
    ss = np.random.SeedSequence([seed, n, int(snr_db * 10), 0 if noisy == "rx" else 1])
    rng = np.random.default_rng(ss.spawn(1)[0])
    grid = GridSpec(FS, 4990.0, 5010.0, 0.01)
    err = np.empty(reps)
    for r, sub in enumerate(ss.spawn(reps + 1)[1:]):
        shift = 5000.0 + float(rng.uniform(0.0, 1.0))
        p = generate(SignalSpec(n=n, snr_db=snr_db, noisy=noisy, shift=shift, delay=float(rng.uniform(0, 3))), sub)
        err[r] = cafest.estimate("parabolic-interp", p.ref, p.rx, grid, base="czt").f_hat - shift
    return err


def _mc(n, snr_db, noisy, reps=2000):
    err = _mc_errors(n, snr_db, noisy, reps)
    return float(np.mean(err**2))


@pytest.mark.slow
@pytest.mark.parametrize("snr_db", [20.0, 25.0, 30.0])
def test_ml_estimator_reaches_the_tone_bound_at_high_snr(snr_db):
    n, reps = 2000, 2000
    ratio = _mc(n, snr_db, "rx", reps) / crlb.tone_std_hz(FS, n, snr_db) ** 2
    se = np.sqrt(2.0 / (reps - 1))  # sampling error of a variance estimate
    assert abs(ratio - 1.0) < 3 * se + 0.01  # inside the confidence interval (fixed seeds)


@pytest.mark.slow
def test_other_noise_variance_convention_would_be_rejected():
    n, reps = 2000, 2000
    v = _mc(n, 25.0, "rx", reps)
    assert v / (np.sqrt(2.0) * crlb.tone_std_hz(FS, n, 25.0)) ** 2 < 1 - 5 * np.sqrt(2.0 / (reps - 1))


@pytest.mark.slow
@pytest.mark.parametrize("snr_db", [0.0, 5.0, 20.0, 30.0])
def test_both_noisy_cross_correlation_follows_the_cross_term_form_not_the_deterministic_bound(snr_db):
    n, reps = 2000, 2000
    v = _mc(n, snr_db, "both", reps)
    se = np.sqrt(2.0 / (reps - 1))
    ratio_cross_term = v / crlb.cross_term_form_std_hz(FS, n, snr_db, snr_db) ** 2
    ratio_det = v / crlb.det_std_hz(FS, n, snr_db, snr_db) ** 2
    assert abs(ratio_cross_term - 1.0) < 3 * se + 0.01
    assert ratio_det > 1 - 3 * se  # the true CRB is never beaten
    if snr_db == 0.0:
        assert ratio_det > 1.3  # clear gap to the deterministic bound at 0 dB

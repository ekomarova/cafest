"""dtft-newton: agreement with a dense-grid search of the direct sum, closed forms, derivatives, the bounded-search
fallback, edge cases (short signal, band edges, unknown delay) and invalid arguments."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.methods.dtft_newton import _power_and_derivatives, refine_peak
from cafest.signals import SignalSpec, generate
from reference.direct import caf_direct
from reference.zoom_peak import peak_by_zoom

FS = 600e3
EPS = float(np.finfo(np.float64).eps)
DEFAULT_TOL_HZ = 1e-6  # the default of tol_hz


def _coarse_interval(ref, rx, grid):
    """[peak - bin, peak + bin] around the strongest in-band bin of the unpadded spectrum, from NumPy alone."""
    n = ref.shape[0]
    spec = np.fft.fft(rx * np.conj(ref))
    f = np.fft.fftfreq(n, d=1.0 / grid.fs)
    inband = np.flatnonzero((f >= grid.f_min) & (f <= grid.f_max))
    peak = f[inband[int(np.argmax(np.abs(spec[inband])))]]
    return peak - grid.fs / n, peak + grid.fs / n


@pytest.mark.parametrize("shift", [0.0, 1234.5678, 2345.6, 4999.9, -2345.6])
@pytest.mark.parametrize("modulation", ["msk", "psk2"])
def test_a_noiseless_tone_is_recovered_to_rounding(shift, modulation):
    # msk and psk2 have a constant envelope, so rx * conj(ref) is exactly a tone that fills the frame
    n = 1000
    p = generate(SignalSpec(modulation=modulation, n=n, shift=shift), seed=1)
    grid = GridSpec(FS, -5000.0, 5000.0, 100.0)
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid)
    # rounding of the phases (up to 2 pi f n / fs) and of the sums: a few eps times the largest frequency
    assert abs(r.f_hat - shift) <= 100 * EPS * max(abs(shift), grid.fs / n)
    assert not r.diagnostics["fallback"]


@pytest.mark.parametrize("modulation,snr_db", [("msk", 10.0), ("psk2", 0.0), ("qam16", 10.0)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noisy_result_equals_the_peak_of_the_direct_sum(modulation, snr_db, seed):
    # the SNR is far above the threshold of the estimator (processing gain 10 log10(N) = 30 dB), so the interval of
    # one bin on each side of the strongest bin holds one peak
    n = 1000
    shift = float(np.random.default_rng(seed).uniform(500.0, 9500.0))
    p = generate(SignalSpec(modulation=modulation, n=n, shift=shift, snr_db=snr_db), seed=seed)
    grid = GridSpec(FS, 0.0, 10e3, 100.0)
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid)
    lo, hi = _coarse_interval(p.ref, p.rx, grid)
    expected = peak_by_zoom(p.ref, p.rx, FS, lo, hi)
    # |A| is flat at its peak: a search that compares values cannot place the peak better than about sqrt(eps) of the
    # width of the main lobe (fs / n), because a shift of the peak changes |A| by less than its rounding error
    assert abs(r.f_hat - expected) <= np.sqrt(EPS) * (FS / n)
    assert lo <= r.f_hat <= hi
    # Newton's own accuracy is much finer: the step it would take next is far below the tolerance, and a tighter
    # tolerance changes nothing (quadratic convergence)
    z = p.rx * np.conj(p.ref)
    m = np.arange(n) - 0.5 * (n - 1)
    _, p1, p2 = _power_and_derivatives(z, m, m * m, r.f_hat, FS)
    assert abs(p1 / p2) <= DEFAULT_TOL_HZ * 1e-3
    tight = cafest.estimate("dtft-newton", p.ref, p.rx, grid, tol_hz=1e-12).f_hat
    assert abs(r.f_hat - tight) <= DEFAULT_TOL_HZ * 1e-3


def test_agrees_with_hierarchical_to_half_its_fine_step():
    step_hz = 0.01
    grid = GridSpec(FS, 0.0, 10e3, 1.0)
    for seed in range(5):
        shift = float(np.random.default_rng(seed).uniform(500.0, 9500.0))
        p = generate(SignalSpec(n=2000, shift=shift, snr_db=10.0), seed=seed)
        hier = cafest.estimate("hierarchical", p.ref, p.rx, grid, step_hz=step_hz).f_hat
        newton = cafest.estimate("dtft-newton", p.ref, p.rx, grid).f_hat
        # the czt node nearest to the continuous peak is within half a step of it
        assert abs(newton - hier) <= step_hz / 2 + 1e-9


def test_two_samples_have_a_closed_form_peak():
    # z = [1, exp(j theta)]: |A(f)|^2 = 2 + 2 cos(theta - 2 pi f / fs), largest at f = fs * theta / (2 pi)
    theta = 0.8
    ref = np.ones(2, complex)
    rx = np.array([1.0, np.exp(1j * theta)])
    grid = GridSpec(FS, -300e3, 300e3, 1000.0)
    r = cafest.estimate("dtft-newton", ref, rx, grid)
    assert r.f_hat == pytest.approx(FS * theta / (2 * np.pi), abs=1e-6)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_result_is_not_clipped_to_the_band_and_stays_within_one_bin_of_it(sign):
    n = 1000
    bin_hz = FS / n
    # the band holds the bins 0 and sign * 600 Hz only; the strongest in-band bin is the second one
    grid = GridSpec(FS, *sorted((0.0, sign * 1000.0)), 100.0)
    just_outside = sign * 1100.0  # between the bins 600 and 1200 Hz (in magnitude), where the stronger bin is outside
    p = generate(SignalSpec(n=n, shift=just_outside), seed=1)
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid)
    assert r.diagnostics["coarse_hz"] == sign * 600.0
    assert r.diagnostics["start_hz"] == sign * 900.0  # half a bin towards the stronger bin outside the band
    assert not grid.f_min <= r.f_hat <= grid.f_max and r.f_hat == pytest.approx(just_outside, abs=1e-6)
    # a tone more than one bin beyond the band: the search interval ends one bin from the strongest in-band bin
    p = generate(SignalSpec(n=n, shift=sign * 2200.0), seed=1)
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid)
    assert abs(r.f_hat - r.diagnostics["coarse_hz"]) <= bin_hz
    assert grid.f_min - bin_hz <= r.f_hat <= grid.f_max + bin_hz


def test_k_changes_only_the_coarse_step():
    n, shift = 1000, 2345.6
    p = generate(SignalSpec(n=n, shift=shift), seed=1)
    grid = GridSpec(FS, 0.0, 10e3, 100.0)
    for k in (1, 4, 10):
        r = cafest.estimate("dtft-newton", p.ref, p.rx, grid, k=k)
        assert r.f_hat == pytest.approx(shift, abs=1e-8), k
        assert r.diagnostics["bin_hz"] == pytest.approx(FS / (k * (n // k)))


def test_unknown_delay_finds_the_lag_and_the_frequency():
    m, delay, shift = 600, 12, 1234.4
    ref = generate(SignalSpec(n=m), seed=2).ref_clean
    rx = np.zeros(delay + m + 20, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(rx.size) / FS)
    grid = GridSpec(FS, 0.0, 3000.0, 100.0)
    r = cafest.estimate("dtft-newton", ref, rx, grid, lags=(0, 30), keep_caf=True)
    assert r.tau_hat == delay and r.diagnostics["two_stage"] and r.diagnostics["coarse_tau"] == delay
    # at the true lag the product is the tone exp(2 j pi shift (k + delay) / fs) times |ref|^2 = const
    assert r.f_hat == pytest.approx(shift, abs=1e-8)
    assert r.caf.shape[0] == 31  # the coarse spectra of all lags in the window


def test_keep_caf_returns_the_coarse_in_band_spectrum():
    p = generate(SignalSpec(n=1000, shift=2345.6, snr_db=10.0), seed=1)
    grid = GridSpec(FS, 0.0, 10e3, 100.0)
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid, keep_caf=True)
    coarse = cafest.estimate("fft-unpadded", p.ref, p.rx, grid, keep_caf=True)
    np.testing.assert_array_equal(r.caf, coarse.caf)
    assert r.diagnostics["coarse_hz"] == coarse.f_hat
    assert cafest.estimate("dtft-newton", p.ref, p.rx, grid).caf is None


def test_power_and_derivatives_match_finite_differences_of_the_direct_sum():
    n = 500
    rng = np.random.default_rng(3)
    z = rng.standard_normal(n) + 1j * rng.standard_normal(n) + np.exp(2j * np.pi * 2345.6 * np.arange(n) / FS)
    m = np.arange(n) - 0.5 * (n - 1)
    f0, h = 2400.0, 1e-2
    w = FS / n  # width of the main lobe: the scale on which P varies
    ones = np.ones(n, complex)

    def power(f):
        return float(np.abs(caf_direct(ones, z, np.array([f]), FS)[0]) ** 2)

    p0, p1, p2 = _power_and_derivatives(z, m, m * m, f0, FS)
    assert p0 == pytest.approx(power(f0), rel=1e-12)
    # central differences: the truncation error is about (h / w)^2 of the quantity, the rounding error eps * P / h
    fd1 = (power(f0 + h) - power(f0 - h)) / (2 * h)
    fd2 = (power(f0 + h) - 2 * power(f0) + power(f0 - h)) / h**2
    assert p1 == pytest.approx(fd1, abs=10 * ((h / w) ** 2 * abs(p1) + EPS * p0 / h))
    assert p2 == pytest.approx(fd2, abs=10 * ((h / w) ** 2 * abs(p2) + EPS * p0 / h**2))


def test_bounded_search_takes_over_when_the_curvature_at_the_start_is_not_negative():
    n = 1000
    bin_hz = FS / n
    f_true = 2345.6
    z = np.exp(2j * np.pi * f_true * np.arange(n) / FS)
    lo, hi = f_true - bin_hz, f_true + bin_hz  # the nulls of the main lobe: one peak inside
    start = f_true + 0.95 * bin_hz  # near a null the power is convex
    m = np.arange(n) - 0.5 * (n - 1)
    assert _power_and_derivatives(z, m, m * m, start, FS)[2] > 0.0
    f, evaluations, fallback = refine_peak(z, FS, start, lo, hi, DEFAULT_TOL_HZ, 20)
    assert fallback and evaluations > 0
    # the bounded search stops within its tolerance plus sqrt(eps) of the offset from the centre of the interval
    assert abs(f - f_true) <= 3 * (DEFAULT_TOL_HZ + np.sqrt(EPS) * bin_hz)


def test_bounded_search_takes_over_after_max_iter_steps():
    p = generate(SignalSpec(n=1000, shift=2345.6), seed=1)
    grid = GridSpec(FS, 0.0, 10e3, 100.0)
    # the parabolic start is off by a fraction of a bin, so one step is longer than the tolerance
    r = cafest.estimate("dtft-newton", p.ref, p.rx, grid, max_iter=1)
    assert r.diagnostics["fallback"]
    assert abs(r.f_hat - 2345.6) <= 3 * (DEFAULT_TOL_HZ + np.sqrt(EPS) * FS / 1000)


def test_newton_converges_in_a_few_steps_and_does_not_fall_back_on_noisy_signals():
    grid = GridSpec(FS, 0.0, 10e3, 100.0)
    for seed in range(10):
        shift = float(np.random.default_rng(seed).uniform(500.0, 9500.0))
        p = generate(SignalSpec(n=2000, shift=shift, snr_db=5.0), seed=seed)
        r = cafest.estimate("dtft-newton", p.ref, p.rx, grid)
        assert not r.diagnostics["fallback"] and r.diagnostics["n_iter"] <= 10, seed


@pytest.mark.parametrize("lags", [None, (0, 3)])
@pytest.mark.parametrize("tol_hz", [0.0, -1.0, float("nan"), float("inf")])
def test_tol_hz_that_is_not_positive_and_finite_is_rejected_with_its_value(tol_hz, lags):
    p = generate(SignalSpec(n=100, snr_db=20.0, shift=1000.0), seed=1)
    grid = GridSpec(FS, 0.0, 3000.0, 100.0)
    with pytest.raises(ValueError, match=rf"tol_hz must be a positive finite number, got {tol_hz}"):
        cafest.estimate("dtft-newton", p.ref, p.rx, grid, lags=lags, tol_hz=tol_hz)


@pytest.mark.parametrize("lags", [None, (0, 3)])
@pytest.mark.parametrize("max_iter", [0, -3])
def test_max_iter_below_one_is_rejected_with_its_value(max_iter, lags):
    p = generate(SignalSpec(n=100, snr_db=20.0, shift=1000.0), seed=1)
    grid = GridSpec(FS, 0.0, 3000.0, 100.0)
    with pytest.raises(ValueError, match=rf"max_iter must be at least 1, got {max_iter}"):
        cafest.estimate("dtft-newton", p.ref, p.rx, grid, lags=lags, max_iter=max_iter)

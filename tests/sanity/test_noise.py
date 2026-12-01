"""Monte-Carlo with noise: bias, agreement of equivalent methods, RMSE against the tone bound, trends, outliers.

Statistical limits come from the distribution of each statistic at the false-alarm level of expected_values.py. A
grid method's error is n - r: estimation noise n (standard deviation = the tone bound) minus the rounding residue r,
uniform over one step because the shift is uniform over many cells.
"""

from __future__ import annotations

from functools import cache

import expected_values as ex
import numpy as np
import pytest
from sanity_common import GRID_1HZ, GRID_10HZ, SAMPLE_RATE_HZ, fixed_seed

import cafest
from cafest import GridSpec, crlb
from cafest.signals import SignalSpec, generate

pytestmark = pytest.mark.slow

SIGNAL_LEN = 10000


@cache
def _realisations(r, n, snr_db, noisy, tag):
    """r realisations with the shift uniform in [0, 10 kHz]; seeds are fixed, so every method sees the same data."""
    out = []
    for i in range(r):
        seed = fixed_seed(8, tag, i)
        shift = float(np.random.default_rng(seed).uniform(0.0, 10e3))
        p = generate(SignalSpec(n=n, shift=shift, snr_db=snr_db, noisy=noisy), seed)
        out.append((p.ref, p.rx, shift))
    return out


def _errors(method, data, grid=GRID_1HZ, **kw):
    return np.array([cafest.estimate(method, s1, s2, grid, **kw).f_hat - f for s1, s2, f in data])


def _rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def _crb(n, snr_db):
    return crlb.tone_std_hz(SAMPLE_RATE_HZ, n, snr_db)


def _gaussian_interval(sigma, r):
    """Interval of the RMSE of r Gaussian errors with standard deviation sigma."""
    return ex.rmse_interval(sigma**2, 3 * sigma**4, r)


def _quantised_interval(sigma, step, r):
    """Interval of the RMSE of r errors n - r for noise sigma and a grid of the given step."""
    return ex.rmse_interval(*ex.quantised_noise_moments(sigma, step), r)


# Clean reference, noise in rx (N = 10000, 10 dB).

RUNS = 200
COMPARED_METHODS = [
    ("fft-zeropad", {}),
    ("czt", {}),
    ("hierarchical", {"step_hz": ex.REFINE_STEP_HZ}),
    ("dtft-newton", {}),
    ("three-bin-interp", {"variant": "candan"}),
    ("three-bin-interp", {"variant": "jacobsen"}),
    ("three-bin-interp", {"variant": "logparabola"}),
    ("parabolic-interp", {}),
]


def _name(case):
    return case[0] + ("-" + case[1]["variant"] if "variant" in case[1] else "")


@cache
def _errors_of(method_name, variant):
    kw = {"variant": variant} if variant else {}
    if method_name == "hierarchical":
        kw["step_hz"] = ex.REFINE_STEP_HZ
    return _errors(method_name, _realisations(RUNS, SIGNAL_LEN, 10.0, "rx", 1), **kw)


@pytest.mark.parametrize("case", COMPARED_METHODS, ids=_name)
def test_bias_is_within_the_standard_error_of_the_mean(case):
    e = _errors_of(case[0], case[1].get("variant"))
    # zero mean for a shift uniform over many bins (the parabola's bias is odd and averages out)
    assert abs(e.mean()) < ex.mean_bound(e)


def _is_maximiser(a, f_hat, bound):
    """f_hat is a node where the CZT magnitude is the maximum, up to rounding."""
    return a[int(round((f_hat - GRID_1HZ.f_min) / GRID_1HZ.df))] >= a.max() - bound


def test_grid_methods_pick_a_maximiser_of_the_same_caf():
    data = _realisations(RUNS, SIGNAL_LEN, 10.0, "rx", 1)
    names = (("fft-zeropad", {}), ("filterbank-overlap-save", {}), ("filterbank-scipy", {}), ("block-decim", {"d": 1}))
    misses = dict.fromkeys([n for n, _ in names] + ["czt"], 0)
    rows = {k: [] for k in misses}
    for s1, s2, shift in data:
        ref = cafest.estimate("czt", s1, s2, GRID_1HZ, keep_caf=True)
        a = np.abs(ref.caf)
        bound = ex.czt_error(
            SIGNAL_LEN, GRID_1HZ.n_points, a.max()
        )  # the czt value itself is only known to this accuracy
        rows["czt"].append(ref.f_hat - shift)
        for name, kw in names:
            if name == "fft-zeropad":
                f_hat = cafest.estimate(name, s1, s2, GRID_1HZ, **kw).f_hat
            else:
                # same nodes, narrow band (a full-band filter bank takes seconds per call)
                g = GridSpec(SAMPLE_RATE_HZ, round(shift) - 100.0, round(shift) + 100.0, 1.0)
                f_hat = cafest.estimate(name, s1, s2, g, **kw).f_hat
            rows[name].append(f_hat - shift)
            misses[name] += not _is_maximiser(a, f_hat, bound)
        misses["czt"] += not _is_maximiser(a, ref.f_hat, bound)
    # these methods evaluate the same CAF, so each returns a maximiser of the czt magnitude (ties within rounding)
    assert all(v == 0 for v in misses.values()), misses


def test_full_band_filter_banks_on_a_few_realisations():
    data = _realisations(RUNS, SIGNAL_LEN, 10.0, "rx", 1)[:3]  # a full-band filter bank costs ~7 s per call
    for s1, s2, _ in data:
        ref = cafest.estimate("czt", s1, s2, GRID_1HZ, keep_caf=True)
        a = np.abs(ref.caf)
        bound = ex.czt_error(SIGNAL_LEN, GRID_1HZ.n_points, a.max())
        for name in ("filterbank-overlap-save", "filterbank-scipy"):
            assert _is_maximiser(a, cafest.estimate(name, s1, s2, GRID_1HZ).f_hat, bound)


@pytest.mark.parametrize("case", COMPARED_METHODS, ids=_name)
def test_rmse_against_the_tone_bound(case):
    e = _errors_of(case[0], case[1].get("variant"))
    crb = _crb(SIGNAL_LEN, 10.0)
    rm = _rmse(e)
    # no estimator beats the tone bound
    assert rm >= _gaussian_interval(crb, RUNS)[0]
    if case[0] == "hierarchical":
        # the CAF peak is the maximum-likelihood estimate and the SNR is far above threshold: bound noise plus rounding
        lo, hi = _quantised_interval(crb, ex.REFINE_STEP_HZ, RUNS)
        assert lo <= rm <= hi
    if case[0] == "dtft-newton":
        # the same estimator without a grid: the error is the estimation noise alone
        lo, hi = _gaussian_interval(crb, RUNS)
        assert lo <= rm <= hi


@pytest.mark.parametrize("axis,values", [("snr", [0.0, 5.0, 10.0, 15.0, 20.0]), ("n", [1000, 5000, 10000])])
def test_rmse_follows_the_bound_with_snr_and_with_length(axis, values):
    r = 100
    hier, czt, newton = [], [], []
    for v in values:
        n, snr = (SIGNAL_LEN, v) if axis == "snr" else (v, 10.0)
        data = _realisations(r, n, snr, "rx", 2)
        hier.append(_rmse(_errors("hierarchical", data, GRID_1HZ, step_hz=ex.REFINE_STEP_HZ)))
        czt.append(_rmse(_errors("czt", data, GRID_1HZ)))
        newton.append(_rmse(_errors("dtft-newton", data, GRID_1HZ)))
        crb = _crb(n, snr)
        # each point matches its own prediction: bound noise plus rounding to the grid
        lo, hi = _quantised_interval(crb, ex.REFINE_STEP_HZ, r)
        assert lo <= hier[-1] <= hi, (axis, v, hier[-1], lo, hi)
        lo, hi = _quantised_interval(crb, GRID_1HZ.df, r)
        assert lo <= czt[-1] <= hi, (axis, v, czt[-1], lo, hi)
        lo, hi = _gaussian_interval(crb, r)
        assert lo <= newton[-1] <= hi, (axis, v, newton[-1], lo, hi)


def test_zero_padded_fft_rmse_is_the_bound_plus_rounding_to_the_grid():
    data = _realisations(RUNS, SIGNAL_LEN, 20.0, "rx", 3)
    rm = _rmse(_errors("fft-zeropad", data))
    sigma = _crb(SIGNAL_LEN, 20.0)
    lo, hi = _quantised_interval(sigma, GRID_1HZ.df, RUNS)
    # variance bound^2 + df^2 / 12
    assert lo <= rm <= hi


def _bias_rms_bins(n, variant):
    """RMS bias (in bins) of an interpolator for an offset uniform on (-0.5, 0.5)."""
    deltas = np.linspace(-0.5, 0.5, 401)[1:-1]
    t = np.exp(2j * np.pi * np.outer(deltas, np.arange(n)) / n)
    spectrum = np.fft.fft(t, axis=1)
    off = np.array([ex.three_bin_offsets(*s[[-1, 0, 1]], n)[variant] for s in spectrum])
    return float(np.sqrt(np.mean((off - deltas) ** 2)))


def test_interpolators_rank_as_their_closed_form_bias_predicts():
    ids = ["parabolic-interp", "three-bin-jacobsen", "three-bin-candan", "three-bin-logparabola"]
    res = {
        i: _rmse(_errors_of(*("parabolic-interp", None) if i == "parabolic-interp" else ("three-bin-interp", i[10:])))
        for i in ids
    }
    bin_hz, crb = SAMPLE_RATE_HZ / SIGNAL_LEN, _crb(SIGNAL_LEN, 10.0)
    # predicted RMSE: bound noise plus the closed-form bias
    pred = {i: float(np.sqrt(crb**2 + (bin_hz * _bias_rms_bins(SIGNAL_LEN, i)) ** 2)) for i in ids}
    se = ex.rmse_rel_se(crb**2, 3 * crb**4, RUNS)
    # where the predicted gap exceeds the sampling error, the measured order is the predicted one
    for a in ids:
        for b in ids:
            if pred[a] < pred[b] * (1 - 2 * ex.SIGMA_LIMIT * se):
                assert res[a] < res[b], (a, b, res[a], res[b], pred[a], pred[b])


def test_both_channels_noisy_against_the_deterministic_bound_and_the_cross_term_form():
    data = _realisations(RUNS, SIGNAL_LEN, 10.0, "both", 4)
    rm = _rmse(_errors("hierarchical", data, step_hz=ex.REFINE_STEP_HZ))
    det, cross_term = (
        crlb.det_std_hz(SAMPLE_RATE_HZ, SIGNAL_LEN, 10.0, 10.0),
        crlb.cross_term_form_std_hz(SAMPLE_RATE_HZ, SIGNAL_LEN, 10.0, 10.0),
    )
    # det is the true bound for an unknown signal; the cross-term form (SNR of the product of the two noisy signals)
    # is the benchmark for the CAF peak, not a bound
    assert rm >= _gaussian_interval(det, RUNS)[0]
    lo, hi = _quantised_interval(cross_term, ex.REFINE_STEP_HZ, RUNS)
    assert lo <= rm <= hi


# Quantisation floor of the grid step, and outliers at low SNR.


@pytest.mark.parametrize("method", ["fft-zeropad", "czt"])
def test_quantisation_floor(method):
    n, r, df = 500, 2000, 10.0
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, df)
    rng = np.random.default_rng(fixed_seed(9))
    errs = []
    for i in range(r):
        shift = 3600.0 + rng.uniform(-df / 2, df / 2)
        p = generate(SignalSpec(n=n, shift=shift), fixed_seed(9, 1, i))
        errs.append(cafest.estimate(method, p.ref, p.rx, g).f_hat - shift)
    rm = _rmse(np.array(errs))
    # uniform error over one step: RMSE = step / sqrt(12)
    lo, hi = _quantised_interval(0.0, df, r)
    assert lo <= rm <= hi


def test_outlier_fraction_follows_the_rice_rayleigh_model():
    n, r = 1000, 200
    g = GRID_10HZ
    bin_hz = SAMPLE_RATE_HZ / n
    n_bins = (g.f_max - g.f_min) / bin_hz  # independent periodogram bins in the search band
    snrs = list(range(-35, 6, 3))
    frac, model = [], []
    for snr in snrs:
        errs = []
        for i in range(r):
            seed = fixed_seed(10, snr + 100, i)
            shift = float(np.random.default_rng(seed).uniform(1000.0, 9000.0))
            p = generate(SignalSpec(n=n, shift=shift, snr_db=float(snr)), seed)
            errs.append(cafest.estimate("czt", p.ref, p.rx, g).f_hat - shift)
        frac.append(float(np.mean(np.abs(errs) > bin_hz)))
        model.append(ex.outlier_probability(float(snr), n, n_bins))
    # an outlier is a peak more than one bin from the tone; the fraction is a binomial count (plus one run of
    # granularity)
    for s, f, p in zip(snrs, frac, model):
        assert abs(f - p) <= ex.SIGMA_LIMIT * np.sqrt(p * (1 - p) / r) + 1 / r, (s, f, p)
    # at the highest SNR the model expects no outlier in r runs
    assert 1 - (1 - model[-1]) ** r < ex.RANDOM_FAIL_PROB and frac[-1] == 0.0

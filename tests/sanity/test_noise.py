"""Noisy coarse check (Monte-Carlo, a few hundred runs): bias, agreement of equivalent methods, bound, trends, floors,
threshold.

Every statistical threshold comes from the distribution of the statistic and the false-alarm probability
RANDOM_FAIL_PROB of expected_values.py: sampling error of an RMSE from its second and fourth moment, binomial error
of a count, the Rice-Rayleigh model of outliers. The error of a peak estimator that returns the nearest node of a grid
of step df is n - r, n the estimation noise (standard deviation = the tone bound at high SNR) and r the rounding
residue, uniform on (-df/2, df/2) because the true shift is uniform over many cells
(expected_values.quantised_noise_moments).
"""

from __future__ import annotations

from functools import cache

import expected_values as ex
import numpy as np
import pytest
from sanity_common import FS, record

import cafest
from cafest import GridSpec
from cafest.core import crlb
from cafest.core.signals import SignalSpec, generate

pytestmark = pytest.mark.slow

N = 10000
G1 = GridSpec(FS, 0.0, 10e3, 1.0)


@cache
def _realisations(r, n, snr_db, noisy, tag):
    """r realisations: shift uniform in [0, 10 kHz], complex white noise; seeds fixed, identical for every method."""
    out = []
    for i in range(r):
        sd = [20261022, 8, tag, i]
        shift = float(np.random.default_rng(sd).uniform(0.0, 10e3))
        p = generate(SignalSpec(n=n, shift=shift, snr_db=snr_db, noisy=noisy), sd)
        out.append((p.ref, p.rx, shift))
    return out


def _errors(method, data, grid=G1, **kw):
    return np.array([cafest.estimate(method, s1, s2, grid, **kw).f_hat - f for s1, s2, f in data])


def _rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def _crb(n, snr_db):
    return crlb.tone_std_hz(FS, n, snr_db)


def _gaussian_interval(sigma, r):
    """Interval of the RMSE of r zero-mean Gaussian errors of standard deviation sigma."""
    return ex.rmse_interval(sigma**2, 3 * sigma**4, r)


def _quantised_interval(sigma, step, r):
    """Interval of the RMSE of r errors n - rounding residue (grid of the given step)."""
    return ex.rmse_interval(*ex.quantised_noise_moments(sigma, step), r)


# Monte-Carlo with a clean reference and noise in rx (N = 10000, 10 dB, shift uniform in 0 .. 10 kHz): bias, agreement
# of equivalent methods,
# RMSE against the tone bound, trends with SNR and length, interpolators against each other, noise in both channels.

R8 = 200
METHODS_8 = [
    ("fft-zeropad", {}),
    ("czt", {}),
    ("hierarchical", {"step_hz": ex.REFINE_STEP_HZ}),
    ("three-bin-interp", {"variant": "candan"}),
    ("three-bin-interp", {"variant": "jacobsen"}),
    ("three-bin-interp", {"variant": "logparabola"}),
    ("parabolic-interp", {}),
]


def _name(m):
    return m[0] + ("-" + m[1]["variant"] if "variant" in m[1] else "")


@cache
def _err8(method_name, variant):
    kw = {"variant": variant} if variant else {}
    if method_name == "hierarchical":
        kw["step_hz"] = ex.REFINE_STEP_HZ
    return _errors(method_name, _realisations(R8, N, 10.0, "rx", 1), **kw)


@pytest.mark.parametrize("m", METHODS_8, ids=_name)
def test_bias_is_within_the_standard_error_of_the_mean(m):
    e = _err8(m[0], m[1].get("variant"))
    record("bias", _name(m), {"mean": e.mean(), "std": e.std(ddof=1), "rmse": _rmse(e)})
    # the error has zero mean for a shift uniform over many bins (the bias of the parabola is odd in the offset and
    # averages out): |mean| below SIGMA_LIMIT standard errors of the mean
    assert abs(e.mean()) < ex.mean_bound(e)


def _is_maximiser(a, f_hat, bound):
    """f_hat is a node of the CZT grid G1 whose magnitude is the maximum, up to rounding."""
    return a[int(round((f_hat - G1.f_min) / G1.df))] >= a.max() - bound


def test_grid_methods_pick_a_maximiser_of_the_same_caf():
    data = _realisations(R8, N, 10.0, "rx", 1)
    names = (("fft-zeropad", {}), ("filterbank-overlap-save", {}), ("filterbank-scipy", {}), ("block-decim", {"d": 1}))
    misses = dict.fromkeys([n for n, _ in names] + ["czt"], 0)
    rows = {k: [] for k in misses}
    for s1, s2, shift in data:
        ref = cafest.estimate("czt", s1, s2, G1, keep_caf=True)
        a = np.abs(ref.caf)
        bound = ex.czt_error(N, G1.n_points, a.max())  # the czt value itself is only known to this accuracy
        rows["czt"].append(ref.f_hat - shift)
        for name, kw in names:
            if name == "fft-zeropad":
                f_hat = cafest.estimate(name, s1, s2, G1, **kw).f_hat
            else:
                # same nodes as the full band, only the band is narrow (a full-band filter bank costs seconds per call)
                g = GridSpec(FS, round(shift) - 100.0, round(shift) + 100.0, 1.0)
                f_hat = cafest.estimate(name, s1, s2, g, **kw).f_hat
            rows[name].append(f_hat - shift)
            misses[name] += not _is_maximiser(a, f_hat, bound)
        misses["czt"] += not _is_maximiser(a, ref.f_hat, bound)
    record("equivalence", "rmse", {k: _rmse(np.array(v)) for k, v in rows.items()})
    record("equivalence", "non_maximisers", misses)
    # these methods evaluate the same CAF: each returns a node at which the czt magnitude is the largest up to rounding
    # (a tie of two nodes within rounding may go either way)
    assert all(v == 0 for v in misses.values()), misses


def test_full_band_filter_banks_on_a_few_realisations():
    data = _realisations(R8, N, 10.0, "rx", 1)[:3]  # a full-band filter bank costs ~7 s per call
    for s1, s2, _ in data:
        ref = cafest.estimate("czt", s1, s2, G1, keep_caf=True)
        a = np.abs(ref.caf)
        bound = ex.czt_error(N, G1.n_points, a.max())
        for name in ("filterbank-overlap-save", "filterbank-scipy"):
            assert _is_maximiser(a, cafest.estimate(name, s1, s2, G1).f_hat, bound)


@pytest.mark.parametrize("m", METHODS_8, ids=_name)
def test_rmse_against_the_tone_bound(m):
    e = _err8(m[0], m[1].get("variant"))
    crb = _crb(N, 10.0)
    rm = _rmse(e)
    record("rmse-vs-bound", _name(m), rm / crb)
    # no estimator can beat the tone bound: the RMSE is not below the lower end of the interval of a Gaussian error with
    # standard deviation = bound
    assert rm >= _gaussian_interval(crb, R8)[0]
    if m[0] == "hierarchical":
        # the CAF peak is the maximum-likelihood estimate and the SNR after integration is far above threshold
        # (10 dB + 40 dB of processing gain): its RMSE is that of bound noise plus rounding to the fine grid
        lo, hi = _quantised_interval(crb, ex.REFINE_STEP_HZ, R8)
        assert lo <= rm <= hi


@pytest.mark.parametrize("axis,values", [("snr", [0.0, 5.0, 10.0, 15.0, 20.0]), ("n", [1000, 5000, 10000])])
def test_rmse_follows_the_bound_with_snr_and_with_length(axis, values):
    r = 100
    hier, czt = [], []
    for v in values:
        n, snr = (N, v) if axis == "snr" else (v, 10.0)
        data = _realisations(r, n, snr, "rx", 2)
        hier.append(_rmse(_errors("hierarchical", data, GridSpec(FS, 0.0, 10e3, 1.0), step_hz=ex.REFINE_STEP_HZ)))
        czt.append(_rmse(_errors("czt", data, G1)))
        crb = _crb(n, snr)
        # the bound falls with SNR and length; each point must sit inside the interval of its own prediction: bound
        # noise plus rounding to the fine grid (hierarchical) or to the 1 Hz grid (czt)
        lo, hi = _quantised_interval(crb, ex.REFINE_STEP_HZ, r)
        assert lo <= hier[-1] <= hi, (axis, v, hier[-1], lo, hi)
        lo, hi = _quantised_interval(crb, G1.df, r)
        assert lo <= czt[-1] <= hi, (axis, v, czt[-1], lo, hi)
    record("trends", axis, {"values": values, "hierarchical": hier, "czt": czt})


def test_zero_padded_fft_rmse_is_the_bound_plus_rounding_to_the_grid():
    data = _realisations(R8, N, 20.0, "rx", 3)
    rm = _rmse(_errors("fft-zeropad", data))
    sigma = _crb(N, 20.0)
    lo, hi = _quantised_interval(sigma, G1.df, R8)
    record("quantisation-plus-bound", "fft-zeropad", {"rmse": rm, "expected": float(np.sqrt(sigma**2 + G1.df**2 / 12))})
    # e = n - r with r uniform on (-df/2, df/2): variance bound^2 + df^2 / 12
    assert lo <= rm <= hi


def _bias_rms_bins(n, variant):
    """RMS (in bins) of the closed-form bias of an interpolator for an offset uniform on (-0.5, 0.5)."""
    deltas = np.linspace(-0.5, 0.5, 401)[1:-1]
    t = np.exp(2j * np.pi * np.outer(deltas, np.arange(n)) / n)
    spectrum = np.fft.fft(t, axis=1)
    off = np.array([ex.three_bin_offsets(*s[[-1, 0, 1]], n)[variant] for s in spectrum])
    return float(np.sqrt(np.mean((off - deltas) ** 2)))


def test_interpolators_rank_as_their_closed_form_bias_predicts():
    ids = ["parabolic-interp", "three-bin-jacobsen", "three-bin-candan", "three-bin-logparabola"]
    res = {
        i: _rmse(_err8(*("parabolic-interp", None) if i == "parabolic-interp" else ("three-bin-interp", i[10:])))
        for i in ids
    }
    bin_hz, crb = FS / N, _crb(N, 10.0)
    # predicted RMSE: bound noise plus the closed-form bias of the formula for an offset uniform over a bin
    pred = {i: float(np.sqrt(crb**2 + (bin_hz * _bias_rms_bins(N, i)) ** 2)) for i in ids}
    record("three-bin-vs-parabola", "rmse", res)
    record("three-bin-vs-parabola", "predicted", pred)
    se = ex.rmse_rel_se(crb**2, 3 * crb**4, R8)
    # whenever the predicted gap exceeds the sampling error of both RMSEs, the measured order is the predicted one
    for a in ids:
        for b in ids:
            if pred[a] < pred[b] * (1 - 2 * ex.SIGMA_LIMIT * se):
                assert res[a] < res[b], (a, b, res[a], res[b], pred[a], pred[b])


def test_both_channels_noisy_against_the_deterministic_bound_and_the_cross_term_form():
    data = _realisations(R8, N, 10.0, "both", 4)
    rm = _rmse(_errors("hierarchical", data, step_hz=ex.REFINE_STEP_HZ))
    det, cross_term = crlb.det_std_hz(FS, N, 10.0, 10.0), crlb.cross_term_form_std_hz(FS, N, 10.0, 10.0)
    record(
        "both-noisy",
        "hierarchical",
        {
            "rmse": rm,
            "crb_det": det,
            "cross_term_form": cross_term,
            "ratio_det": rm / det,
            "ratio_cross_term": rm / cross_term,
        },
    )
    # true bound for a deterministic unknown signal (SNR_det = 1/(1/SNR1 + 1/SNR2)); the 'cross-term form' (SNR of the
    # product of the two noisy signals) is the benchmark of the CAF-peak estimator, not a bound: the RMSE sits in the
    # interval of Gaussian noise of that standard deviation plus rounding to the fine grid
    assert rm >= _gaussian_interval(det, R8)[0]
    lo, hi = _quantised_interval(cross_term, ex.REFINE_STEP_HZ, R8)
    assert lo <= rm <= hi


# Noiseless quantisation floor of the grid step, and the SNR below which large outliers appear.


@pytest.mark.parametrize("method", ["fft-zeropad", "czt"])
def test_quantisation_floor(method):
    n, r, df = 500, 2000, 10.0
    g = GridSpec(FS, 0.0, 10e3, df)
    rng = np.random.default_rng([20261022, 9])
    errs = []
    for i in range(r):
        shift = 3600.0 + rng.uniform(-df / 2, df / 2)
        p = generate(SignalSpec(n=n, shift=shift), [20261022, 9, 1, i])
        errs.append(cafest.estimate(method, p.ref, p.rx, g).f_hat - shift)
    rm = _rmse(np.array(errs))
    record("quantisation-floor", method, {"rmse": rm, "expected": df / np.sqrt(12)})
    # uniform error over one step: RMSE = step / sqrt(12), within the sampling error of r uniform errors
    lo, hi = _quantised_interval(0.0, df, r)
    assert lo <= rm <= hi


def test_outlier_fraction_follows_the_rice_rayleigh_model():
    n, r = 1000, 200
    g = GridSpec(FS, 0.0, 10e3, 10.0)
    bin_hz = FS / n
    n_bins = (g.f_max - g.f_min) / bin_hz  # independent periodogram bins in the search band
    snrs = list(range(-35, 6, 3))
    frac, model = [], []
    for snr in snrs:
        errs = []
        for i in range(r):
            sd = [20261022, 10, snr + 100, i]
            shift = float(np.random.default_rng(sd).uniform(1000.0, 9000.0))
            p = generate(SignalSpec(n=n, shift=shift, snr_db=float(snr)), sd)
            errs.append(cafest.estimate("czt", p.ref, p.rx, g).f_hat - shift)
        frac.append(float(np.mean(np.abs(errs) > bin_hz)))
        model.append(ex.outlier_probability(float(snr), n, n_bins))
    record("snr-threshold", "outlier_fraction", {"snr_db": snrs, "fraction": frac, "model": model})
    # an outlier is a peak more than one bin from the tone: the observed fraction is a binomial count of r runs with the
    # model probability (one run of granularity added for the counting)
    for s, f, p in zip(snrs, frac, model):
        assert abs(f - p) <= ex.SIGMA_LIMIT * np.sqrt(p * (1 - p) / r) + 1 / r, (s, f, p)
    # the most favourable SNR of the sweep must be one where the model expects no outlier in r runs at all
    assert 1 - (1 - model[-1]) ** r < ex.RANDOM_FAIL_PROB and frac[-1] == 0.0

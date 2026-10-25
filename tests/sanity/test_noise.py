"""Noisy coarse check (Monte-Carlo, a few hundred runs): bias, agreement of equivalent methods, bound, trends, floors,
threshold."""

from __future__ import annotations

from functools import cache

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


# Sampling error of an RMSE from r runs: 1/sqrt(2 (r-1)) (5.0% at r = 200, 7.1% at r = 100).
def _se(r):
    return 1.0 / np.sqrt(2 * (r - 1))  # relative sampling error of an RMSE


def _crb(n, snr_db):
    return crlb.tone_std_hz(FS, n, snr_db)


# Monte-Carlo with a clean reference and noise in rx (N = 10000, 10 dB, shift uniform in 0 .. 10 kHz): bias, agreement
# of equivalent methods,
# RMSE against the tone bound, trends with SNR and length, interpolators against each other, noise in both channels.

R8 = 200
METHODS_8 = [
    ("fft-zeropad", {}),
    ("czt", {}),
    ("hierarchical", {}),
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
    return _errors(method_name, _realisations(R8, N, 10.0, "rx", 1), **kw)


@pytest.mark.parametrize("m", METHODS_8, ids=_name)
def test_bias_is_within_three_standard_errors(m):
    e = _err8(m[0], m[1].get("variant"))
    record("bias", _name(m), {"mean": e.mean(), "std": e.std(ddof=1), "rmse": _rmse(e)})
    # the error has zero mean for a shift uniform over many bins; 3 standard errors of the mean (the bias of the
    # parabola is odd in the offset and averages out)
    assert abs(e.mean()) < 3 * e.std(ddof=1) / np.sqrt(R8)


def test_grid_methods_agree_on_the_same_realisations():
    data = _realisations(R8, N, 10.0, "rx", 1)
    ref = np.array([cafest.estimate("czt", s1, s2, G1).f_hat for s1, s2, _ in data])
    zp = np.array([cafest.estimate("fft-zeropad", s1, s2, G1).f_hat for s1, s2, _ in data])
    narrow = {}
    for name, kw in (("filterbank-overlap-save", {}), ("filterbank-scipy", {}), ("block-decim", {"d": 1})):
        f = []
        for s1, s2, shift in data:
            # same nodes as the full band, only the band is narrow
            g = GridSpec(FS, round(shift) - 100.0, round(shift) + 100.0, 1.0)
            f.append(cafest.estimate(name, s1, s2, g, **kw).f_hat)
        narrow[name] = np.array(f)
    truth = np.array([f for _, _, f in data])
    rm = {
        "czt": _rmse(ref - truth),
        "fft-zeropad": _rmse(zp - truth),
        **{k: _rmse(v - truth) for k, v in narrow.items()},
    }
    dis = {
        "fft-zeropad": int(np.sum(np.abs(zp - ref) > 1e-6)),
        **{k: int(np.sum(np.abs(v - ref) > 1e-6)) for k, v in narrow.items()},
    }
    record("equivalence", "rmse", rm)
    record("equivalence", "disagreements_with_czt", dis)
    for k, c in dis.items():
        # these methods compute the same CAF (equal to ~1e-10), so only ties of the maximum can differ: at most 1% of
        # the runs
        assert c <= 0.01 * R8, (k, c)
    for k, v in rm.items():
        # same realisations, same peaks: RMSE equal within 1%
        assert abs(v / rm["czt"] - 1) <= 0.01, (k, v)


def test_full_band_filter_banks_on_a_few_realisations():
    data = _realisations(R8, N, 10.0, "rx", 1)[:3]  # a full-band filter bank costs ~7 s per call
    for s1, s2, _ in data:
        ref = cafest.estimate("czt", s1, s2, G1).f_hat
        for name in ("filterbank-overlap-save", "filterbank-scipy"):
            assert abs(cafest.estimate(name, s1, s2, G1).f_hat - ref) <= 1e-6


@pytest.mark.parametrize("m", METHODS_8, ids=_name)
def test_rmse_against_the_tone_bound(m):
    e = _err8(m[0], m[1].get("variant"))
    ratio = _rmse(e) / _crb(N, 10.0)
    record("rmse-vs-bound", _name(m), ratio)
    # no estimator can beat the tone bound (0.0740 Hz at N = 10000, 10 dB): allow 3 sampling errors, i.e. ratio >= 0.85.
    # Upper limit for hierarchical: the CAF peak is the maximum-likelihood estimate and the SNR after integration is far
    # above threshold
    # (10 dB + 40 dB of processing gain), so about 1.0 x the bound; earlier Monte-Carlo runs gave variance ratios of
    # 0.99-1.05; 1.15 leaves room for the 0.01 Hz step and 5% sampling error.
    assert ratio >= 1 - 3 * _se(R8)
    if m[0] == "hierarchical":
        assert ratio <= 1.15


@pytest.mark.parametrize("axis,values", [("snr", [0.0, 5.0, 10.0, 15.0, 20.0]), ("n", [1000, 5000, 10000])])
def test_rmse_decreases_with_snr_and_with_length(axis, values):
    r = 100
    hier, czt = [], []
    for v in values:
        n, snr = (N, v) if axis == "snr" else (v, 10.0)
        data = _realisations(r, n, snr, "rx", 2)
        hier.append(_rmse(_errors("hierarchical", data, GridSpec(FS, 0.0, 10e3, 1.0))))
        czt.append(_rmse(_errors("czt", data, G1)))
    record("trends", axis, {"values": values, "hierarchical": hier, "czt": czt})
    # each 5 dB step should cut the RMSE by 0.56 (bound ~ 10^(-SNR/20)), each N step by ~N^-1.5: far outside the 7%
    # sampling error
    assert all(b < a for a, b in zip(hier, hier[1:]))
    assert all(
        b <= a * (1 + 3 * _se(r)) for a, b in zip(czt, czt[1:])
    )  # quantisation floor: non-increasing within 3 sigma


def test_zero_padded_fft_rmse_is_sqrt_crb_squared_plus_step_squared_over_12():
    data = _realisations(R8, N, 20.0, "rx", 3)
    rm = _rmse(_errors("fft-zeropad", data))
    expect = np.sqrt(_crb(N, 20.0) ** 2 + 1.0 / 12)
    record("quantisation-plus-bound", "fft-zeropad", {"rmse": rm, "expected": expect})
    # high-SNR heuristic: quantisation (step/sqrt(12) = 0.289 Hz) adds to the bound (0.0234 Hz at 20 dB); tolerance 20%
    # as agreed
    assert abs(rm / expect - 1) <= 0.20


def test_three_bin_interpolation_is_not_worse_than_the_parabola():
    par = _rmse(_err8("parabolic-interp", None))
    res = {v: _rmse(_err8("three-bin-interp", v)) for v in ("jacobsen", "candan", "logparabola")}
    record("three-bin-vs-parabola", "rmse", {"parabolic-interp": par, **res})
    # parabola bias reaches 0.23 bin = 14 Hz at N = 10000 (bin 60 Hz); Jacobsen/Candan are unbiased for a full-length
    # rectangular window
    assert res["jacobsen"] <= par and res["candan"] <= par


def test_both_channels_noisy_against_the_deterministic_bound_and_the_cross_term_form():
    data = _realisations(R8, N, 10.0, "both", 4)
    rm = _rmse(_errors("hierarchical", data))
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
    # true bound for a deterministic unknown signal (SNR_det = 1/(1/SNR1 + 1/SNR2) = 5); the 'cross-term form' (SNR of
    # the product of the two noisy signals)
    # is the benchmark of the CAF-peak estimator, not a bound: earlier runs gave variance ratios of 0.95-1.04 to it, so
    # 0.85-1.15 on the RMSE ratio
    assert rm >= (1 - 3 * _se(R8)) * det
    assert 0.85 <= rm / cross_term <= 1.15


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
    # uniform error over one step: RMSE = step/sqrt(12) = 2.887 Hz; its sampling error at R = 2000 is 1.0%, so 5% is
    # five sigma
    assert abs(rm / (df / np.sqrt(12)) - 1) <= 0.05


def test_snr_threshold_is_recorded():
    n, r = 1000, 200
    g = GridSpec(FS, 0.0, 10e3, 10.0)
    snrs = list(range(-35, 6, 3))
    frac = []
    for snr in snrs:
        errs = []
        for i in range(r):
            sd = [20261022, 10, snr + 100, i]
            shift = float(np.random.default_rng(sd).uniform(1000.0, 9000.0))
            p = generate(SignalSpec(n=n, shift=shift, snr_db=float(snr)), sd)
            errs.append(cafest.estimate("czt", p.ref, p.rx, g).f_hat - shift)
        frac.append(float(np.mean(np.abs(errs) > FS / n)))
    above = [s for s, f in zip(snrs, frac) if f >= 0.01]
    record(
        "snr-threshold",
        "outlier_fraction",
        {"snr_db": snrs, "fraction": frac, "highest_snr_with_outliers_ge_1pct": max(above) if above else None},
    )
    # only asserted: +4 dB (30 dB of processing gain at N = 1000) has no outliers, -35 dB has many; the threshold itself
    # is recorded
    assert frac[-1] == 0.0 and frac[0] > 0.10

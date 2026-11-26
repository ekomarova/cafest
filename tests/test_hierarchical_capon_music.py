"""hierarchical, capon-burg (Capon) and music (MUSIC) through the public API: sign convention, accuracy, composition,
lag search."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

FS = 600e3
GRID = GridSpec(FS, -1000.0, 10000.0, 1.0)


def _pair(shift, n=10000, snr=20.0, seed=4, delay=0.3):
    return generate(SignalSpec(n=n, snr_db=snr, shift=shift, delay=delay), seed=seed)


@pytest.mark.parametrize(
    "method,kw,tol",
    [
        ("hierarchical", {}, 0.6),
        ("capon-sample", {"order": 200}, 0.6),
        ("music", {"order": 200}, 0.6),
        ("capon-burg", {}, 6.0),
        ("hierarchical", {"coarse": "parabolic-interp"}, 0.6),
    ],
)
@pytest.mark.parametrize("shift", [5004.37, -312.6, 30.2])
def test_peak_is_at_the_signed_shift(method, kw, tol, shift):
    """One convention for all methods (also e(f) of Capon/MUSIC): a positive shift gives a positive frequency, negative
    a negative.
    capon-burg (Burg) is an order of magnitude less accurate (about 40x the CRB in the order scan,
    tools/experiments/sweep_parameter.py), hence the loose tolerance."""
    p = _pair(shift)
    r = cafest.estimate(method, p.ref, p.rx, GRID, **kw)
    assert abs(r.f_hat - shift) < tol


def test_hierarchical_matches_the_fine_stage_alone_and_improves_the_coarse_estimate():
    shift = 5004.37
    p = _pair(shift)
    r5 = cafest.estimate("hierarchical", p.ref, p.rx, GRID, keep_caf=True)
    r0 = cafest.estimate("fft-unpadded", p.ref, p.rx, GRID)
    d = r5.diagnostics
    assert d["coarse_hz"] == r0.f_hat and d["bin_hz"] == FS / 10000 and d["fine"] == "czt"
    assert d["n_fine"] == int(np.ceil(60.0 / 0.01)) * 2 + 1  # hw = max(50 Hz, 1 coarse bin = 60 Hz)
    assert abs(r5.f_hat - shift) < abs(r0.f_hat - shift) and abs(r5.f_hat - shift) < 0.5


@pytest.mark.parametrize("fine", ["filterbank-overlap-save", "filterbank-scipy"])
def test_hierarchical_with_filterbank_fine_stage_equals_czt_fine_stage(fine):
    p = _pair(5004.37, n=2000)
    kw = dict(halfwidth_hz=5.0, halfwidth_min_bins=0.0, step_hz=0.5)
    a = cafest.estimate("hierarchical", p.ref, p.rx, GRID, keep_caf=True, fine="czt", **kw)
    b = cafest.estimate("hierarchical", p.ref, p.rx, GRID, keep_caf=True, fine=fine, **kw)
    np.testing.assert_allclose(b.caf, a.caf, rtol=1e-8, atol=1e-9 * np.abs(a.caf).max())
    assert a.f_hat == b.f_hat


def test_refinement_window_follows_max_of_50hz_and_one_coarse_bin():
    p = _pair(1234.5, n=2000)  # coarse bin fs/N = 300 Hz > 50 Hz
    r = cafest.estimate("music", p.ref, p.rx, GRID)
    assert r.diagnostics["n_fine"] == 2 * int(np.ceil(300.0 / 0.01)) + 1
    r = cafest.estimate("music", p.ref, p.rx, GRID, halfwidth_min_bins=0.0)
    assert r.diagnostics["n_fine"] == 2 * 5000 + 1


def test_capon_burg_music_orders_follow_the_default_fractions_and_the_code_variant():
    p = _pair(2000.0, n=2200)
    assert (
        cafest.estimate("capon-burg", p.ref, p.rx, GRID).diagnostics["order"] == 11
    )  # default fraction 0.005 N (Burg)
    assert cafest.estimate("capon-sample", p.ref, p.rx, GRID).diagnostics["order"] == 110  # default fraction 0.05 N
    d = cafest.estimate("music", p.ref, p.rx, GRID).diagnostics
    assert d["order"] == 110 and d["signal_dim"] == 1  # 0.05 N, one tone
    assert (
        cafest.estimate("capon-burg", p.ref, p.rx, GRID, code_variant=True).diagnostics["order"] == 24
    )  # code variant N/90
    assert (
        cafest.estimate("music", p.ref, p.rx, GRID, code_variant=True).diagnostics["order"] == 20
    )  # code variant N/110
    assert cafest.estimate("music", p.ref, p.rx, GRID, order_frac=0.02).diagnostics["order"] == 44
    assert cafest.estimate("music", p.ref, p.rx, GRID, order=33, order_frac=0.02).diagnostics["order"] == 33


def test_music_svd_and_eigh_drivers_agree_through_the_api():
    p = _pair(777.7, n=5000)
    a = cafest.estimate("music", p.ref, p.rx, GRID, driver="svd", order=100)
    b = cafest.estimate("music", p.ref, p.rx, GRID, driver="eigh", order=100)
    assert a.f_hat == pytest.approx(b.f_hat, abs=0.011)


@pytest.mark.parametrize("method", ["hierarchical", "capon-sample", "music"])
def test_unknown_delay_finds_delay_and_shift(method):
    m, delay, shift = 2000, 37, 1234.4
    ref = generate(SignalSpec(n=m), seed=3).ref_clean
    nx = delay + m + 60
    rx = np.zeros(nx, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(nx) / FS)
    rng = np.random.default_rng(5)
    rx += (rng.standard_normal(nx) + 1j * rng.standard_normal(nx)) * np.sqrt(10 ** (-2.0) / 2)
    g = GridSpec(FS, 0.0, 3000.0, 100.0)
    r = cafest.estimate(method, ref, rx, g, lags=(0, 100))
    assert r.tau_hat == delay and r.diagnostics["two_stage"] is True
    assert abs(r.f_hat - shift) < 3.0


def test_parameter_validation():
    p = _pair(1000.0, n=2000)
    with pytest.raises(ValueError):
        cafest.estimate("hierarchical", p.ref, p.rx, GRID, coarse="no-such-method")
    with pytest.raises(ValueError):
        cafest.estimate("hierarchical", p.ref, p.rx, GRID, fine="no-such-method")
    with pytest.raises(ValueError):
        cafest.estimate("capon-burg", p.ref, p.rx, GRID, acm="nope")
    with pytest.raises(ValueError):
        cafest.estimate("music", p.ref, p.rx, GRID, driver="nope")


def test_music_svd_and_eigh_drivers_give_the_same_pseudo_spectrum():
    p = generate(SignalSpec(n=4000, snr_db=20.0, shift=500.0), seed=9)
    g = GridSpec(FS, 0.0, 2000.0, 100.0)
    a = cafest.estimate("music", p.ref, p.rx, g, driver="svd", keep_caf=True)
    b = cafest.estimate("music", p.ref, p.rx, g, driver="eigh", keep_caf=True)
    sa, sb = np.abs(a.caf), np.abs(b.caf)
    np.testing.assert_allclose(sa / sa.max(), sb / sb.max(), rtol=1e-6)  # same pseudo-spectrum => same projector

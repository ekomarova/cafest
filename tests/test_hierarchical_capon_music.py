"""hierarchical, capon-burg (Capon) and music (MUSIC) through the public API: sign convention, accuracy, composition, mode B."""

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

FS = 600e3
GRID = GridSpec(FS, -1000.0, 10000.0, 1.0)


def _pair(shift, n=10000, snr=20.0, seed=4, delay=0.3):
    return generate(SignalSpec(n=n, snr_db=snr, shift=shift, delay=delay), seed=seed)


@pytest.mark.parametrize("method,kw", [("hierarchical", {}), ("capon-burg", {}), ("music", {}), ("capon-burg", {"acm": "burg"}), ("hierarchical", {"coarse": "parabolic-interp"})])
@pytest.mark.parametrize("shift", [5004.37, -312.6, 30.2])
def test_peak_is_at_plus_shift_d12(method, kw, shift):
    """One convention for all methods (also e(f) of Capon/MUSIC): a positive shift gives a positive frequency, negative a negative."""
    p = _pair(shift)
    r = cafest.estimate(method, p.ref, p.rx, GRID, **kw)
    tol = 3.0 if kw.get("acm") == "burg" else 0.6
    assert abs(r.f_hat - shift) < tol


def test_hierarchical_matches_the_fine_stage_alone_and_improves_the_coarse_estimate():
    shift = 5004.37
    p = _pair(shift)
    r5 = cafest.estimate("hierarchical", p.ref, p.rx, GRID, keep_caf=True)
    r0 = cafest.estimate("fft-unpadded", p.ref, p.rx, GRID)
    d = r5.diagnostics
    assert d["coarse_hz"] == r0.f_hat and d["bin_hz"] == FS / 10000 and d["fine"] == "czt"
    assert d["n_fine"] == int(np.ceil(60.0 / 0.01)) * 2 + 1                          # hw = max(50 Hz, 1 coarse bin = 60 Hz)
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
    p = _pair(1234.5, n=2000)                                                   # coarse bin fs/N = 300 Hz > 50 Hz
    r = cafest.estimate("music", p.ref, p.rx, GRID)
    assert r.diagnostics["n_fine"] == 2 * int(np.ceil(300.0 / 0.01)) + 1
    r = cafest.estimate("music", p.ref, p.rx, GRID, halfwidth_min_bins=0.0)
    assert r.diagnostics["n_fine"] == 2 * 5000 + 1


def test_capon_burg_music_defaults_use_the_legacy_order_constants_and_record_the_signal_dimension():
    p = _pair(2000.0, n=9900)
    assert cafest.estimate("capon-burg", p.ref, p.rx, GRID).diagnostics["order"] == 110       # N / 90
    d = cafest.estimate("music", p.ref, p.rx, GRID).diagnostics
    assert d["order"] == 90 and d["signal_dim"] == 1                                  # N / 110, one tone


def test_music_svd_and_eigh_drivers_agree_through_the_api():
    p = _pair(777.7, n=5000)
    a = cafest.estimate("music", p.ref, p.rx, GRID, driver="svd")
    b = cafest.estimate("music", p.ref, p.rx, GRID, driver="eigh")
    assert a.f_hat == pytest.approx(b.f_hat, abs=0.011)


@pytest.mark.parametrize("method", ["hierarchical", "capon-burg", "music"])
def test_mode_b_finds_delay_and_shift(method):
    m, delay, shift = 2000, 37, 1234.4
    ref = generate(SignalSpec(n=m), seed=3).ref_clean
    nx = delay + m + 60
    rx = np.zeros(nx, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(nx) / FS)
    rng = np.random.default_rng(5)
    rx += (rng.standard_normal(nx) + 1j * rng.standard_normal(nx)) * np.sqrt(10 ** (-2.0) / 2)
    g = GridSpec(FS, 0.0, 3000.0, 100.0)
    r = cafest.estimate(method, ref, rx, g, mode="B", lags=(0, 100))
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

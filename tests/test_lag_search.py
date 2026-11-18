"""Lag-window search (unknown delay)."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.methods import fft_zeropad
from cafest.signals import SignalSpec, generate
from reference.direct import caf_direct

FS = 600e3
RNG = np.random.default_rng(np.random.SeedSequence(77))


def cx(n):
    return RNG.standard_normal(n) + 1j * RNG.standard_normal(n)


def _pair_with_delay(m=200, delay=57, extra=120, shift=1234.4, snr=15.0, seed=3):
    """rx = [zeros(delay), ref] * exp(j 2 pi shift n / fs) + noise, length delay + m + extra (the true lag is
    `delay`)."""
    ref = generate(SignalSpec(n=m), seed=seed).ref_clean
    nx = delay + m + extra
    rx = np.zeros(nx, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(nx) / FS)
    rng = np.random.default_rng(seed)
    var = 10 ** (-snr / 10)
    rx += (rng.standard_normal(nx) + 1j * rng.standard_normal(nx)) * np.sqrt(var / 2)
    return ref, rx


GRID = GridSpec(FS, 0.0, 3000.0, 100.0)
LAGS = (-30, 260)


# ------------------------------------------------------------------ lag-window search equivalence
def test_all_unknown_delay_methods_give_the_same_caf_and_match_the_definition():
    m, nx = 60, 150
    ref, rx = cx(m), cx(nx)
    lags = (-(m - 1), nx - 1)  # the full lag range, partial overlaps included
    res = {
        name: cafest.estimate(name, ref, rx, GRID, lags=lags, keep_caf=True, **kw)
        for name, kw in (
            ("fft-zeropad", {}),
            ("czt", {}),
            ("filterbank-overlap-save", {"c": 2}),
            ("filterbank-scipy", {}),
        )
    }
    exp = np.stack([caf_direct(ref, rx, GRID.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
    for r in res.values():
        np.testing.assert_allclose(r.caf, exp, rtol=1e-9, atol=1e-9 * np.abs(exp).max())
    assert len({(r.f_hat, r.tau_hat) for r in res.values()}) == 1


@pytest.mark.parametrize(
    "method,kw",
    [
        ("fft-zeropad", {}),
        ("czt", {}),
        ("filterbank-overlap-save", {"c": 2}),
        ("filterbank-scipy", {}),
        ("fft-unpadded", {"k": 1}),
        ("parabolic-interp", {"base": "fft-zeropad"}),
        ("three-bin-interp", {"variant": "candan"}),
    ],
)
def test_unknown_delay_finds_the_delay_and_the_shift(method, kw):
    ref, rx = _pair_with_delay()
    r = cafest.estimate(method, ref, rx, GRID, lags=LAGS, **kw)
    assert r.tau_hat == 57
    bin_hz = FS / len(ref) if method in ("fft-unpadded", "three-bin-interp") else GRID.df
    assert abs(r.f_hat - 1234.4) < (bin_hz / 2 + 1 if method != "three-bin-interp" else 5.0)


def test_unknown_delay_diagnostics_and_memory_metrics():
    ref, rx = _pair_with_delay()
    r = cafest.estimate("czt", ref, rx, GRID, lags=(0, 100), keep_caf=True)
    d = r.diagnostics
    assert d["n_lags"] == 101 and d["lags"] == (0, 100)
    assert d["caf_bytes"] == 101 * GRID.n_points * 16 == r.caf.nbytes
    t = cafest.estimate("parabolic-interp", ref, rx, GRID, lags=(0, 100), base="fft-zeropad").diagnostics
    assert t["two_stage"] is True and t["coarse_tau"] == 57


@pytest.mark.parametrize(
    "method,kw",
    [
        ("fft-zeropad", {}),
        ("czt", {}),
        ("filterbank-overlap-save", {"c": 2}),
        ("filterbank-scipy", {}),
        ("fft-unpadded", {"k": 2}),
    ],
)
def test_unknown_delay_chunking_does_not_change_values(method, kw):
    ref, rx = _pair_with_delay(m=80, delay=20, extra=40)
    big = cafest.estimate(method, ref, rx, GRID, lags=(-10, 60), keep_caf=True, **kw).caf
    small = cafest.estimate(method, ref, rx, GRID, lags=(-10, 60), keep_caf=True, mem_budget_mb=0.001, **kw).caf
    np.testing.assert_allclose(small, big, rtol=1e-11, atol=1e-11 * np.abs(big).max())


def test_unknown_delay_window_validation():
    ref, rx = _pair_with_delay()
    with pytest.raises(ValueError, match="equal length"):
        cafest.estimate("fft-zeropad", ref, rx, GRID)  # no window and rx longer than ref
    with pytest.raises(ValueError):
        cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(5, 1))
    with pytest.raises(ValueError):
        cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(-len(ref), 0))  # below -(M-1)
    with pytest.raises(ValueError):
        cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(0, len(rx)))  # above Nx-1


@pytest.mark.parametrize("lags", [(0.5, 10), (0, 10.0), ("0", "10"), (0, 10, 20), (5,), 5])
def test_lags_must_be_a_pair_of_integers(lags):
    ref, rx = _pair_with_delay()
    with pytest.raises(ValueError, match="pair of integers"):
        cafest.estimate("fft-zeropad", ref, rx, GRID, lags=lags)


def test_numpy_integer_lags_are_accepted_and_tau_hat_is_an_int():
    ref, rx = _pair_with_delay()
    r = cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(np.int64(0), np.int32(100)))
    assert type(r.tau_hat) is int and r.tau_hat == 57
    assert r.diagnostics["lags"] == (0, 100) and all(type(v) is int for v in r.diagnostics["lags"])


def test_mutation_lag_shift_is_detected(monkeypatch):
    ref, rx = cx(40), cx(100)
    exp = np.stack([caf_direct(ref, rx, GRID.freqs(), FS, lag) for lag in range(0, 30)])
    ok = cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(0, 29), keep_caf=True).caf
    assert np.allclose(ok, exp, rtol=1e-9, atol=1e-9)
    orig = fft_zeropad.lag_products
    monkeypatch.setattr(fft_zeropad, "lag_products", lambda r, x, lg: orig(r, x, (lg[0] + 1, lg[1] + 1)))
    bad = cafest.estimate("fft-zeropad", ref, rx, GRID, lags=(0, 29), keep_caf=True).caf
    assert not np.allclose(bad, exp, rtol=1e-9, atol=1e-9)

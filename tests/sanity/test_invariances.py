"""Invariances of the estimates: phase, amplitude, signal swap, conjugation, shifts by whole bins and grid steps."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import ALL, FS, GRID, M, lag_product, pair, record, run, seed, snr_for

from cafest import GridSpec
from reference.direct import caf_direct

N = 3000
BIN = FS / N  # 200 Hz
G = GridSpec(FS, -10e3, 10e3, 10.0)
# 2345.6 Hz is 4.4 Hz from the node 2350 and 5.6 Hz from 2340 of the 10 Hz grid (no tie), and 0.728 bin from the 200 Hz
# bins
F0 = 2345.6  # between nodes of the 10 Hz grid and of the 200 Hz bins


def _bound(m: M, s1, s2) -> float:
    """Largest change of f_hat that rounding (or the finite fine grid) may cause for the signal pair s1, s2.

    grid methods: the node is the same, only the arithmetic of the node differs (eps f_max). hierarchical and the
    pseudo-spectrum methods look for a peak on a fine grid of step REFINE_STEP_HZ: the continuous peak is within half a
    step of the node returned, so two runs of an exact invariance can differ by one step. unpadded interpolators and the
    parabola on a grid: rounding of the bins / grid values propagated through the formula
    (expected_values.offset_error_bounds).
    """
    x = lag_product(s1, s2, 0)
    base = ex.EPS * G.f_max
    if m.family in ("hier", "spec"):
        return ex.REFINE_STEP_HZ / 2 + base
    if m.family == "unpadded" and m.id != "fft-unpadded":
        _, rm, r0, rp = ex.peak_bins(x)
        return 2 * BIN * ex.offset_error_bounds(rm, r0, rp, N)[m.id] + base
    if m.family == "parab_grid":
        a = np.abs(caf_direct(s1, s2, G.freqs(), FS, 0))
        j = int(np.argmax(a))
        return 2 * G.df * ex.offset_error_bounds(*a[j - 1 : j + 2], N)["parabolic-interp"] + base
    return base


def _tol(m: M, *pairs) -> float:
    """Bound for a comparison of runs on the given signal pairs: the sum of their bounds."""
    return sum(_bound(m, s1, s2) for s1, s2 in pairs)


def _base(m, shift=F0, delay=0.0, sd=0, mod="msk"):
    return pair(mod, N, delay=delay, shift=shift, snr_db=snr_for(m), sd=seed(6, sd))


@pytest.mark.parametrize("phi", [0.7, 2.5, -1.3])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_common_phase_does_not_change_the_estimate(m, phi):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    f1 = run(m, s1, s2 * np.exp(1j * phi), G).f_hat
    record("phase-invariance", f"{m.id}@{phi}", abs(f1 - f0))
    assert abs(f1 - f0) <= _tol(m, (s1, s2), (s1, s2 * np.exp(1j * phi)))


@pytest.mark.parametrize("a", [0.01, 3.7, 1000.0])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_amplitude_scale_does_not_change_the_estimate(m, a):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    f1 = run(m, s1, a * s2, G).f_hat
    record("amplitude-invariance", f"{m.id}@{a}", abs(f1 - f0))
    assert abs(f1 - f0) <= _tol(m, (s1, s2), (s1, a * s2))


@pytest.mark.parametrize("m", ALL, ids=repr)
def test_swapping_the_signals_flips_delay_and_shift(m):
    s1, s2 = _base(m, delay=37.0, mod="psk2")
    r = run(m, s1, s2, G, mode="B", lags=(-60, 60))
    rs = run(m, s2, s1, G, mode="B", lags=(-60, 60))
    assert r.tau_hat == 37 and rs.tau_hat == -37
    s1, s2 = _base(m)
    f, fs_ = run(m, s1, s2, G).f_hat, run(m, s2, s1, G).f_hat
    record("swap-symmetry", m.id, abs(f + fs_))
    assert abs(f + fs_) <= _tol(m, (s1, s2), (s2, s1))


@pytest.mark.parametrize("m", ALL, ids=repr)
def test_conjugating_both_signals_flips_the_shift_only(m):
    s1, s2 = _base(m, delay=37.0, mod="psk2")
    r = run(m, s1, s2, G, mode="B", lags=(-60, 60))
    rc = run(m, np.conj(s1), np.conj(s2), G, mode="B", lags=(-60, 60))
    assert rc.tau_hat == r.tau_hat == 37
    s1, s2 = _base(m)
    f, fc = run(m, s1, s2, G).f_hat, run(m, np.conj(s1), np.conj(s2), G).f_hat
    record("conjugation-symmetry", m.id, abs(f + fc))
    assert abs(f + fc) <= _tol(m, (s1, s2), (np.conj(s1), np.conj(s2)))


@pytest.mark.parametrize("k", [1, 3, -2])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_shift_by_whole_bins_moves_the_peak_by_the_same_number_of_bins(m, k):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    p0 = (s1, s2)
    s1, s2 = _base(m, shift=F0 + k * BIN)
    f1 = run(m, s1, s2, G).f_hat
    record("whole-bin-shift", f"{m.id}@{k}", abs(f1 - f0 - k * BIN))
    assert abs(f1 - f0 - k * BIN) <= _tol(m, p0, (s1, s2))


@pytest.mark.parametrize("delta", [10.0, 20.0, 1000.0])
@pytest.mark.parametrize("m", GRID, ids=repr)
def test_shift_by_whole_grid_steps_moves_the_estimate_by_the_same_amount(m, delta):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    p0 = (s1, s2)
    s1, s2 = _base(m, shift=F0 + delta)
    f1 = run(m, s1, s2, G).f_hat
    record("whole-step-shift", f"{m.id}@{delta}", abs(f1 - f0 - delta))
    assert abs(f1 - f0 - delta) <= _tol(m, p0, (s1, s2))

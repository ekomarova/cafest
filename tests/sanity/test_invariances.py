"""Invariances of the estimates: phase, amplitude, signal swap, conjugation, shifts by whole bins and grid steps."""

from __future__ import annotations

import numpy as np
import pytest
from sanity_common import ALL, FS, GRID, M, pair, record, run, seed, snr_for

from cafest import GridSpec

N = 3000
BIN = FS / N  # 200 Hz
G = GridSpec(FS, -10e3, 10e3, 10.0)
# 2345.6 Hz is 4.4 Hz from the node 2350 and 5.6 Hz from 2340 of the 10 Hz grid (no tie), and 0.728 bin from the 200 Hz
# bins
F0 = 2345.6  # between nodes of the 10 Hz grid and of the 200 Hz bins


def _tol(m: M) -> float:
    # exact invariances up to rounding (the largest measured deviation is 1.2e-10 Hz); a pseudo-spectrum peak on the
    # 0.01 Hz fine grid may move by one step
    return 0.011 if m.family == "spec" else 1e-6


def _base(m, shift=F0, delay=0.0, sd=0, mod="msk"):
    return pair(mod, N, delay=delay, shift=shift, snr_db=snr_for(m), sd=seed(6, sd))


@pytest.mark.parametrize("phi", [0.7, 2.5, -1.3])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_common_phase_does_not_change_the_estimate(m, phi):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    f1 = run(m, s1, s2 * np.exp(1j * phi), G).f_hat
    record("phase-invariance", f"{m.id}@{phi}", abs(f1 - f0))
    assert abs(f1 - f0) <= _tol(m)


@pytest.mark.parametrize("a", [0.01, 3.7, 1000.0])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_amplitude_scale_does_not_change_the_estimate(m, a):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    f1 = run(m, s1, a * s2, G).f_hat
    record("amplitude-invariance", f"{m.id}@{a}", abs(f1 - f0))
    assert abs(f1 - f0) <= _tol(m)


@pytest.mark.parametrize("m", ALL, ids=repr)
def test_swapping_the_signals_flips_delay_and_shift(m):
    s1, s2 = _base(m, delay=37.0, mod="psk2")
    r = run(m, s1, s2, G, mode="B", lags=(-60, 60))
    rs = run(m, s2, s1, G, mode="B", lags=(-60, 60))
    assert r.tau_hat == 37 and rs.tau_hat == -37
    s1, s2 = _base(m)
    f, fs_ = run(m, s1, s2, G).f_hat, run(m, s2, s1, G).f_hat
    record("swap-symmetry", m.id, abs(f + fs_))
    assert abs(f + fs_) <= _tol(m)


@pytest.mark.parametrize("m", ALL, ids=repr)
def test_conjugating_both_signals_flips_the_shift_only(m):
    s1, s2 = _base(m, delay=37.0, mod="psk2")
    r = run(m, s1, s2, G, mode="B", lags=(-60, 60))
    rc = run(m, np.conj(s1), np.conj(s2), G, mode="B", lags=(-60, 60))
    assert rc.tau_hat == r.tau_hat == 37
    s1, s2 = _base(m)
    f, fc = run(m, s1, s2, G).f_hat, run(m, np.conj(s1), np.conj(s2), G).f_hat
    record("conjugation-symmetry", m.id, abs(f + fc))
    assert abs(f + fc) <= _tol(m)


@pytest.mark.parametrize("k", [1, 3, -2])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_shift_by_whole_bins_moves_the_peak_by_the_same_number_of_bins(m, k):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    s1, s2 = _base(m, shift=F0 + k * BIN)
    f1 = run(m, s1, s2, G).f_hat
    record("whole-bin-shift", f"{m.id}@{k}", abs(f1 - f0 - k * BIN))
    assert abs(f1 - f0 - k * BIN) <= _tol(m)


@pytest.mark.parametrize("delta", [10.0, 20.0, 1000.0])
@pytest.mark.parametrize("m", GRID, ids=repr)
def test_shift_by_whole_grid_steps_moves_the_estimate_by_the_same_amount(m, delta):
    s1, s2 = _base(m)
    f0 = run(m, s1, s2, G).f_hat
    s1, s2 = _base(m, shift=F0 + delta)
    f1 = run(m, s1, s2, G).f_hat
    record("whole-step-shift", f"{m.id}@{delta}", abs(f1 - f0 - delta))
    assert abs(f1 - f0 - delta) <= _tol(m)

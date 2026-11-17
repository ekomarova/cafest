"""Invariances of the estimates: phase, amplitude, signal swap, conjugation, shifts by whole bins and grid steps."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import (
    ALL_METHODS,
    GRID_METHODS,
    SAMPLE_RATE_HZ,
    SIGNED_GRID_10HZ,
    MethodConfig,
    fixed_seed,
    lag_product,
    pair,
    run,
    snr_for,
)

from reference.direct import caf_direct

SIGNAL_LEN = 3000
BIN_WIDTH_HZ = SAMPLE_RATE_HZ / SIGNAL_LEN  # 200 Hz
TONE_SHIFT_HZ = 2345.6  # between nodes of the 10 Hz grid (no tie) and of the 200 Hz bins


def _bound(method: MethodConfig, s1, s2) -> float:
    """Largest change of f_hat that rounding or the finite fine grid may cause for the pair s1, s2.

    Grid methods: the same node, only its arithmetic differs. Fine-grid methods: half a fine step each, so two runs
    may differ by one step. Interpolators: rounding of the bins propagated through the formula.
    """
    x = lag_product(s1, s2, 0)
    base = ex.EPS * SIGNED_GRID_10HZ.f_max
    if method.family in ("hierarchical", "pseudo_spectrum"):
        return ex.REFINE_STEP_HZ / 2 + base
    if method.family == "unpadded" and method.id != "fft-unpadded":
        _, rm, r0, rp = ex.peak_bins(x)
        return 2 * BIN_WIDTH_HZ * ex.offset_error_bounds(rm, r0, rp, SIGNAL_LEN)[method.id] + base
    if method.family == "parabola_on_grid":
        a = np.abs(caf_direct(s1, s2, SIGNED_GRID_10HZ.freqs(), SAMPLE_RATE_HZ, 0))
        j = int(np.argmax(a))
        return (
            2 * SIGNED_GRID_10HZ.df * ex.offset_error_bounds(*a[j - 1 : j + 2], SIGNAL_LEN)["parabolic-interp"] + base
        )
    return base


def _tol(method: MethodConfig, *pairs) -> float:
    """Bound for a comparison of runs on the given signal pairs: the sum of their bounds."""
    return sum(_bound(method, s1, s2) for s1, s2 in pairs)


def _base(method, shift=TONE_SHIFT_HZ, delay=0.0, case=0, mod="msk"):
    return pair(mod, SIGNAL_LEN, delay=delay, shift=shift, snr_db=snr_for(method), seed=fixed_seed(6, case))


@pytest.mark.parametrize("phi", [0.7, 2.5, -1.3])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_common_phase_does_not_change_the_estimate(method, phi):
    s1, s2 = _base(method)
    f0 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    f1 = run(method, s1, s2 * np.exp(1j * phi), SIGNED_GRID_10HZ).f_hat
    assert abs(f1 - f0) <= _tol(method, (s1, s2), (s1, s2 * np.exp(1j * phi)))


@pytest.mark.parametrize("a", [0.01, 3.7, 1000.0])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_amplitude_scale_does_not_change_the_estimate(method, a):
    s1, s2 = _base(method)
    f0 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    f1 = run(method, s1, a * s2, SIGNED_GRID_10HZ).f_hat
    assert abs(f1 - f0) <= _tol(method, (s1, s2), (s1, a * s2))


@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_swapping_the_signals_flips_delay_and_shift(method):
    s1, s2 = _base(method, delay=37.0, mod="psk2")
    r = run(method, s1, s2, SIGNED_GRID_10HZ, mode="unknown_delay", lags=(-60, 60))
    rs = run(method, s2, s1, SIGNED_GRID_10HZ, mode="unknown_delay", lags=(-60, 60))
    assert r.tau_hat == 37 and rs.tau_hat == -37
    s1, s2 = _base(method)
    f, fs_ = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat, run(method, s2, s1, SIGNED_GRID_10HZ).f_hat
    assert abs(f + fs_) <= _tol(method, (s1, s2), (s2, s1))


@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_conjugating_both_signals_flips_the_shift_only(method):
    s1, s2 = _base(method, delay=37.0, mod="psk2")
    r = run(method, s1, s2, SIGNED_GRID_10HZ, mode="unknown_delay", lags=(-60, 60))
    rc = run(method, np.conj(s1), np.conj(s2), SIGNED_GRID_10HZ, mode="unknown_delay", lags=(-60, 60))
    assert rc.tau_hat == r.tau_hat == 37
    s1, s2 = _base(method)
    f, fc = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat, run(method, np.conj(s1), np.conj(s2), SIGNED_GRID_10HZ).f_hat
    assert abs(f + fc) <= _tol(method, (s1, s2), (np.conj(s1), np.conj(s2)))


@pytest.mark.parametrize("k", [1, 3, -2])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_shift_by_whole_bins_moves_the_peak_by_the_same_number_of_bins(method, k):
    s1, s2 = _base(method)
    f0 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    p0 = (s1, s2)
    s1, s2 = _base(method, shift=TONE_SHIFT_HZ + k * BIN_WIDTH_HZ)
    f1 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    assert abs(f1 - f0 - k * BIN_WIDTH_HZ) <= _tol(method, p0, (s1, s2))


@pytest.mark.parametrize("delta", [10.0, 20.0, 1000.0])
@pytest.mark.parametrize("method", GRID_METHODS, ids=repr)
def test_shift_by_whole_grid_steps_moves_the_estimate_by_the_same_amount(method, delta):
    s1, s2 = _base(method)
    f0 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    p0 = (s1, s2)
    s1, s2 = _base(method, shift=TONE_SHIFT_HZ + delta)
    f1 = run(method, s1, s2, SIGNED_GRID_10HZ).f_hat
    assert abs(f1 - f0 - delta) <= _tol(method, p0, (s1, s2))

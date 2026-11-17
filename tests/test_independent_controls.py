"""CAF checks against expected values from outside the package: scipy.signal.correlate at 0 Hz, and a 4-sample example
worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import correlate

import cafest
from cafest import GridSpec

GRID_METHODS = [
    ("fft-zeropad", {}),
    ("czt", {}),
    ("filterbank-overlap-save", {"c": 2}),
    ("filterbank-scipy", {}),
]


def _complex_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.mark.parametrize("method,kw", GRID_METHODS)
@pytest.mark.parametrize("m,nx", [(64, 64), (64, 100), (33, 80)])
def test_caf_at_zero_frequency_is_the_scipy_cross_correlation_over_all_lags(method, kw, m, nx):
    """A(lag, 0) = sum_k rx[k + lag] conj(ref[k]) is correlate(rx, ref, 'full')[lag + m - 1]; scipy conjugates its
    second argument, so this also pins down which of the two signals is conjugated and the sign of the lag."""
    rng = np.random.default_rng(np.random.SeedSequence([7, m, nx]))
    ref, rx = _complex_noise(rng, m), _complex_noise(rng, nx)
    grid = GridSpec(600e3, 0.0, 1000.0, 50.0)  # the first grid node is exactly 0 Hz
    lags = (-(m - 1), nx - 1)  # every lag with a non-empty overlap, both ends included
    res = cafest.estimate(method, ref, rx, grid, mode="unknown_delay", lags=lags, keep_caf=True, **kw)
    expected = correlate(rx, ref, mode="full")  # index lag + m - 1
    assert res.caf.shape == (nx + m - 1, grid.n_points)
    np.testing.assert_allclose(res.caf[:, 0], expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))


# ref = [1, j, 0, 1], rx = [1, 2, j, 1], fs = 4 Hz, grid 0, 1, 2, 3 Hz, so exp(-2 pi j f k / fs) = (-j)^(f k).
# Lag 0: p[k] = rx[k] conj(ref[k]) = [1, -2j, 0, 1].
#   f=0: 1 - 2j + 0 + 1                    = 2 - 2j
#   f=1: 1 + (-2j)(-j) + 0 + (-j)^3        = 1 - 2 + j = -1 + j
#   f=2: 1 + (-2j)(-1) + 0 + (-1)^3        = 2j
#   f=3: 1 + (-2j)(j) + 0 + j^3            = 1 + 2 - j = 3 - j
# Lag 1 (overlap k = 0..2): p = [2, 1, 0].  Lag -1 (overlap k = 1..3): p = [-j, 0, j] at k = 1, 2, 3.
# The sums over k are formed the same way as for lag 0.
REF4 = np.array([1, 1j, 0, 1])
RX4 = np.array([1, 2, 1j, 1])
HAND_CAF = np.array(
    [
        [0, -2, 0, 2],  # lag -1
        [2 - 2j, -1 + 1j, 2j, 3 - 1j],  # lag 0
        [3, 2 - 1j, 1, 2 + 1j],  # lag 1
    ]
)


@pytest.mark.parametrize("method,kw", GRID_METHODS)
def test_hand_worked_caf_example_unknown_delay(method, kw):
    grid = GridSpec(4.0, 0.0, 3.0, 1.0)
    res = cafest.estimate(method, REF4, RX4, grid, mode="unknown_delay", lags=(-1, 1), keep_caf=True, **kw)
    np.testing.assert_allclose(res.caf, HAND_CAF, atol=1e-12)
    # the largest |A| is 3.16 at lag 0, f = 3 Hz (lag 1 reaches 3.0 at f = 0, lag -1 only 2.0)
    assert res.tau_hat == 0.0
    assert res.f_hat == 3.0


@pytest.mark.parametrize("method,kw", GRID_METHODS)
def test_hand_worked_caf_example_known_delay_is_lag_zero(method, kw):
    grid = GridSpec(4.0, 0.0, 3.0, 1.0)
    res = cafest.estimate(method, REF4, RX4, grid, keep_caf=True, **kw)
    np.testing.assert_allclose(res.caf, HAND_CAF[1], atol=1e-12)
    assert res.f_hat == 3.0

"""Delay recovery without noise (mode B): integer and fractional delays."""

from __future__ import annotations

import expected_values as ex
import pytest
from sanity_common import ALL_METHODS, SAMPLE_RATE_HZ, assert_node, fixed_seed, pair, run, snr_for

from cafest import GridSpec

SIGNAL_LEN = 2000  # a quarter of it is 500 samples = 8 bits at 9600 bit/s and 600 kHz (62.5 samples per bit)
SEARCH_GRID = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)  # frequency band searched, Hz
# s2 has LAG_MARGIN extra samples on each side: lag window (0, 2 * LAG_MARGIN), true lag delay + LAG_MARGIN
LAG_MARGIN = 510
LONG_LEN = 4000  # the slow test: delays of a quarter of the signal length
LONG_MARGIN = 1010


@pytest.mark.parametrize("mod", ["msk", "psk2"])
@pytest.mark.parametrize("d", [0, 1, -1, 7, -7, 500, -500])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_integer_delay_exact(method, d, mod):
    s1, s2 = pair(mod, SIGNAL_LEN, delay=d, snr_db=snr_for(method), seed=fixed_seed(1, abs(d)), ext=LAG_MARGIN)
    r = run(method, s1, s2, SEARCH_GRID, mode="B", lags=(0, 2 * LAG_MARGIN))
    # Constant-modulus copy, whole reference overlapping at every lag: |A| peaks only at the true lag (Cauchy-Schwarz).
    assert r.tau_hat == d + LAG_MARGIN
    # the shift is 0: the first node of every grid
    assert_node(method, r, s1, s2, 0.0, SEARCH_GRID.f_max, lag=r.tau_hat)


@pytest.mark.slow
@pytest.mark.parametrize("d", [1000, -1000])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_integer_delay_quarter_of_the_length(method, d):
    s1, s2 = pair("msk", LONG_LEN, delay=d, snr_db=snr_for(method), seed=fixed_seed(1, 1000), ext=LONG_MARGIN)
    r = run(method, s1, s2, SEARCH_GRID, mode="B", lags=(0, 2 * LONG_MARGIN))
    assert r.tau_hat == d + LONG_MARGIN


@pytest.mark.parametrize("tau", [0.5, 1.5, 7.3, 100.5, -0.5, -7.7])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_fractional_delay_within_half_sample(method, tau):
    s1, s2 = pair(
        "msk", SIGNAL_LEN, delay=tau, snr_db=snr_for(method), seed=fixed_seed(2, int(abs(tau) * 10)), ext=LAG_MARGIN
    )
    r = run(method, s1, s2, SEARCH_GRID, mode="B", lags=(0, 2 * LAG_MARGIN))
    # an integer lag is at most half a sample from a fractional delay (a tie at x.5 may go either way)
    assert abs(r.tau_hat - LAG_MARGIN - tau) <= 0.5 + ex.EPS * (abs(tau) + LAG_MARGIN)

"""Delay recovery without noise (mode B): integer and fractional delays."""

from __future__ import annotations

import pytest
from sanity_common import ALL, FS, pair, run, seed, snr_for, tol_hz

from cafest import GridSpec

N = 2000  # N / 4 = 500 samples = 8 bits at 9600 bit/s and 600 kHz (62.5 samples per bit)
GRID = GridSpec(FS, 0.0, 10e3, 100.0)
BIN = FS / N
W = 510  # s2 is extended by W samples on each side, lag window (0, 2W): true lag = delay + W


@pytest.mark.parametrize("mod", ["msk", "psk2"])
@pytest.mark.parametrize("d", [0, 1, -1, 7, -7, 500, -500])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_integer_delay_exact(m, d, mod):
    s1, s2 = pair(mod, N, delay=d, snr_db=snr_for(m), sd=seed(1, abs(d)), ext=W)
    r = run(m, s1, s2, GRID, mode="B", lags=(0, 2 * W))
    # Cauchy-Schwarz: with the whole reference overlapping at every lag, |A| is largest only at the true lag (the signal
    # is a
    # constant-modulus copy), so the integer delay must come out exactly.
    assert r.tau_hat == d + W
    # The shift is 0: the peak is on the first node of every grid.
    assert abs(r.f_hat) <= tol_hz(m, BIN if m.family in ("unpadded", "spec") else 1.0)


@pytest.mark.slow
@pytest.mark.parametrize("d", [1000, -1000])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_integer_delay_quarter_of_the_length(m, d):
    s1, s2 = pair("msk", 4000, delay=d, snr_db=snr_for(m), sd=seed(1, 1000), ext=1010)
    r = run(m, s1, s2, GRID, mode="B", lags=(0, 2020))
    assert r.tau_hat == d + 1010


@pytest.mark.parametrize("tau", [0.5, 1.5, 7.3, 100.5, -0.5, -7.7])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_fractional_delay_within_half_sample(m, tau):
    s1, s2 = pair("msk", N, delay=tau, snr_db=snr_for(m), sd=seed(2, int(abs(tau) * 10)), ext=W)
    r = run(m, s1, s2, GRID, mode="B", lags=(0, 2 * W))
    # an integer-lag estimate of a fractional delay is at most half a sample away (ties at x.5 may go either way: error
    # exactly 0.5)
    assert abs(r.tau_hat - W - tau) <= 0.5 + 1e-9

"""Edge cases: band edges, negative shifts, lag-window edges, small and odd lengths, input handling, block-decim
lengths."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import ALL_METHODS, SAMPLE_RATE_HZ, MethodConfig, assert_node, fixed_seed, pair, run, snr_for

import cafest
from cafest import GridSpec

SIGNAL_LEN = 3000
SEARCH_GRID = GridSpec(SAMPLE_RATE_HZ, -10e3, 10e3, 10.0)


@pytest.mark.parametrize("shift", [0.0, 10e3, -5000.0])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_shift_at_zero_band_edge_and_negative(method, shift):
    s1, s2 = pair("msk", SIGNAL_LEN, shift=shift, snr_db=snr_for(method), seed=fixed_seed(7, int(abs(shift))))
    r = run(method, s1, s2, SEARCH_GRID)
    assert_node(method, r, s1, s2, shift, SEARCH_GRID.f_max)


@pytest.mark.parametrize("base", ["czt", "fft-zeropad"])
def test_parabolic_interp_at_the_band_edge_stays_on_the_grid(base):
    s1, s2 = pair("msk", SIGNAL_LEN, shift=10e3, seed=fixed_seed(7, 1))
    f = cafest.estimate("parabolic-interp", s1, s2, SEARCH_GRID, base=base).f_hat
    # one neighbour only at the band edge: the parabola falls back to offset 0, so the result is the node
    assert abs(f - 10e3) <= ex.EPS * SEARCH_GRID.f_max


@pytest.mark.parametrize("d", [20, -20])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_delay_at_the_edge_of_the_lag_window(method, d):
    s1, s2 = pair("msk", 1000, delay=d, snr_db=snr_for(method), seed=fixed_seed(7, 2), ext=20)
    r = run(method, s1, s2, GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0), mode="B", lags=(0, 40))
    assert r.tau_hat == d + 20


@pytest.mark.parametrize("lags", [(-1000, 5), (0, 1000), (5, 4)])
def test_lag_window_outside_the_signals_is_an_error(lags):
    s1, s2 = pair("msk", 1000, seed=fixed_seed(7, 3))
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1, s2, GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0), mode="B", lags=lags)


def _node(method: MethodConfig, n: int) -> float:
    """A shift that is a node of the method's own grid for length n (100 Hz grid, or the bin fs/n)."""
    return 3 * SAMPLE_RATE_HZ / n if method.family == "unpadded" else 1800.0


@pytest.mark.parametrize("n", [256, 999, 1001])
@pytest.mark.parametrize("method", [x for x in ALL_METHODS if x.id != "block-decim-d8"], ids=repr)
def test_small_and_odd_lengths(method, n):
    shift = _node(method, n)
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)
    s1, s2 = pair("msk", n, shift=shift, snr_db=snr_for(method), seed=fixed_seed(7, 4, n))
    r = run(method, s1, s2, g)
    assert_node(method, r, s1, s2, shift, g.f_max)


# Input handling: other numeric types and layouts give the same result; unsupported input raises.

INPUT_CHECK_GRID = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)


def _inputs():
    s1, s2 = pair("msk", 1000, shift=2000.0, seed=fixed_seed(7, 5))
    return s1, s2


def test_non_contiguous_input_equals_contiguous():
    s1, s2 = _inputs()
    a = cafest.estimate("czt", s1, s2, INPUT_CHECK_GRID)
    ns1, ns2 = np.empty(2000, complex)[::2], np.empty(2000, complex)[::2]
    ns1[:], ns2[:] = s1, s2
    assert not ns1.flags.c_contiguous
    b = cafest.estimate("czt", ns1, ns2, INPUT_CHECK_GRID)
    assert b.f_hat == a.f_hat and b.diagnostics["input_copied"] and not a.diagnostics["input_copied"]


@pytest.mark.parametrize("dtype", [np.complex64, np.float64, np.float32])
def test_other_numeric_dtypes_are_converted(dtype):
    s1, s2 = _inputs()
    a1, a2 = (np.real(x).astype(dtype) if np.issubdtype(dtype, np.floating) else x.astype(dtype) for x in (s1, s2))
    r = cafest.estimate("czt", a1, a2, INPUT_CHECK_GRID)
    ref = cafest.estimate("czt", np.asarray(a1, complex), np.asarray(a2, complex), INPUT_CHECK_GRID)
    assert r.f_hat == ref.f_hat and r.diagnostics["input_copied"]


@pytest.mark.parametrize("bad", [np.array(["a"] * 1000), np.array([object()] * 1000, dtype=object)])
def test_unsupported_dtype_is_an_error(bad):
    s1, _ = _inputs()
    with pytest.raises((TypeError, ValueError)):
        cafest.estimate("czt", s1, bad, INPUT_CHECK_GRID)


def test_shape_and_name_errors():
    s1, s2 = _inputs()
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1.reshape(10, 100), s2.reshape(10, 100), INPUT_CHECK_GRID)
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1, s2[:-1], INPUT_CHECK_GRID)
    with pytest.raises(KeyError):
        cafest.estimate("no-such-method", s1, s2, INPUT_CHECK_GRID)


# block-decim: length not a multiple of d, shorter than d, and d = 0.


def test_block_decim_length_not_a_multiple_of_d():
    s1, s2 = pair("msk", 1001, shift=1800.0, seed=fixed_seed(7, 6))
    g = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)
    r = cafest.estimate("block-decim", s1, s2, g, d=8)
    # the dropped tail leaves a pure tone on a grid node, so the nearest node is the tone itself
    assert abs(r.f_hat - 1800.0) <= ex.EPS * g.f_max


@pytest.mark.parametrize("n,d", [(4, 8), (7, 8), (1000, 0)])
def test_block_decim_signal_shorter_than_d_or_d_zero_is_an_error(n, d):
    s1, s2 = pair("msk", max(n, 8), seed=fixed_seed(7, 7))
    with pytest.raises(ValueError):
        cafest.estimate("block-decim", s1[:n], s2[:n], GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0), d=d)

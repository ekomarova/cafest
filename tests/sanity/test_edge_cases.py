"""Edge cases: band edges, negative shifts, lag-window edges, small and odd lengths, input handling, block-decim
lengths."""

from __future__ import annotations

import numpy as np
import pytest
from sanity_common import ALL, FS, M, pair, run, seed, snr_for, tol_hz

import cafest
from cafest import GridSpec

N = 3000
G = GridSpec(FS, -10e3, 10e3, 10.0)


@pytest.mark.parametrize("shift", [0.0, 10e3, -5000.0])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_shift_at_zero_band_edge_and_negative(m, shift):
    s1, s2 = pair("msk", N, shift=shift, snr_db=snr_for(m), sd=seed(7, int(abs(shift))))
    f = run(m, s1, s2, G).f_hat
    # hier: half the 0.01 Hz fine step plus float noise; others: see tol_hz
    assert abs(f - shift) <= tol_hz(m, FS / N) or (m.family == "hier" and abs(f - shift) <= 0.006)


@pytest.mark.parametrize("base", ["czt", "fft-zeropad"])
def test_parabolic_interp_at_the_band_edge_stays_on_the_grid(base):
    s1, s2 = pair("msk", N, shift=10e3, sd=seed(7, 1))
    f = cafest.estimate("parabolic-interp", s1, s2, G, base=base).f_hat
    # at the band edge the peak has only one neighbour on the grid: the parabola must fall back to offset 0, so the
    # result is the node
    assert abs(f - 10e3) <= 1e-6


@pytest.mark.parametrize("d", [20, -20])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_delay_at_the_edge_of_the_lag_window(m, d):
    s1, s2 = pair("msk", 1000, delay=d, snr_db=snr_for(m), sd=seed(7, 2), ext=20)
    r = run(m, s1, s2, GridSpec(FS, 0.0, 10e3, 100.0), mode="B", lags=(0, 40))
    assert r.tau_hat == d + 20


@pytest.mark.parametrize("lags", [(-1000, 5), (0, 1000), (5, 4)])
def test_lag_window_outside_the_signals_is_an_error(lags):
    s1, s2 = pair("msk", 1000, sd=seed(7, 3))
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1, s2, GridSpec(FS, 0.0, 10e3, 100.0), mode="B", lags=lags)


def _node(m: M, n: int) -> float:
    """A shift that is a node of the method's own grid for length n (100 Hz grid, or the bin fs/n)."""
    return 3 * FS / n if m.family == "unpadded" else 1800.0


@pytest.mark.parametrize("n", [256, 999, 1001])
@pytest.mark.parametrize("m", [x for x in ALL if x.id != "block-decim-d8"], ids=repr)
def test_small_and_odd_lengths(m, n):
    shift = _node(m, n)
    g = GridSpec(FS, 0.0, 10e3, 100.0)
    s1, s2 = pair("msk", n, shift=shift, snr_db=snr_for(m), sd=seed(7, 4, n))
    f = run(m, s1, s2, g).f_hat
    assert abs(f - shift) <= tol_hz(m, FS / n) or (m.family == "hier" and abs(f - shift) <= 0.006)


# Input conversion and validation: non-contiguous and other numeric arrays are converted without changing the result;
# unsupported types, shapes,
# lengths and method names raise errors.

G_IN = GridSpec(FS, 0.0, 10e3, 100.0)


def _inputs():
    s1, s2 = pair("msk", 1000, shift=2000.0, sd=seed(7, 5))
    return s1, s2


def test_non_contiguous_input_equals_contiguous():
    s1, s2 = _inputs()
    a = cafest.estimate("czt", s1, s2, G_IN)
    ns1, ns2 = np.empty(2000, complex)[::2], np.empty(2000, complex)[::2]
    ns1[:], ns2[:] = s1, s2
    assert not ns1.flags.c_contiguous
    b = cafest.estimate("czt", ns1, ns2, G_IN)
    assert b.f_hat == a.f_hat and b.diagnostics["input_copied"] and not a.diagnostics["input_copied"]


@pytest.mark.parametrize("dtype", [np.complex64, np.float64, np.float32])
def test_other_numeric_dtypes_are_converted(dtype):
    s1, s2 = _inputs()
    a1, a2 = (np.real(x).astype(dtype) if np.issubdtype(dtype, np.floating) else x.astype(dtype) for x in (s1, s2))
    r = cafest.estimate("czt", a1, a2, G_IN)
    ref = cafest.estimate("czt", np.asarray(a1, complex), np.asarray(a2, complex), G_IN)
    assert r.f_hat == ref.f_hat and r.diagnostics["input_copied"]


@pytest.mark.parametrize("bad", [np.array(["a"] * 1000), np.array([object()] * 1000, dtype=object)])
def test_unsupported_dtype_is_an_error(bad):
    s1, _ = _inputs()
    with pytest.raises((TypeError, ValueError)):
        cafest.estimate("czt", s1, bad, G_IN)


def test_shape_and_name_errors():
    s1, s2 = _inputs()
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1.reshape(10, 100), s2.reshape(10, 100), G_IN)
    with pytest.raises(ValueError):
        cafest.estimate("czt", s1, s2[:-1], G_IN)
    with pytest.raises(KeyError):
        cafest.estimate("no-such-method", s1, s2, G_IN)


# block-decim with a length that is not a multiple of d, shorter than d, or with d = 0.


def test_block_decim_length_not_a_multiple_of_d():
    s1, s2 = pair("msk", 1001, shift=1800.0, sd=seed(7, 6))
    r = cafest.estimate("block-decim", s1, s2, GridSpec(FS, 0.0, 10e3, 100.0), d=8)
    # N = 1001 is not a multiple of d = 8: the tail is dropped; 1800 Hz is a node of the 100 Hz grid, so at most half a
    # step off
    assert abs(r.f_hat - 1800.0) <= 50.0


@pytest.mark.parametrize("n,d", [(4, 8), (7, 8), (1000, 0)])
def test_block_decim_signal_shorter_than_d_or_d_zero_is_an_error(n, d):
    s1, s2 = pair("msk", max(n, 8), sd=seed(7, 7))
    with pytest.raises(ValueError):
        cafest.estimate("block-decim", s1[:n], s2[:n], GridSpec(FS, 0.0, 10e3, 100.0), d=d)

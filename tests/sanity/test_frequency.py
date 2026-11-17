"""Frequency-shift recovery without noise: on grid nodes, between nodes, and delay + shift together."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import (
    ALL_METHODS,
    GRID_METHODS,
    HIERARCHICAL_METHODS,
    PARABOLA_ON_GRID_METHODS,
    PSEUDO_SPECTRUM_METHODS,
    SAMPLE_RATE_HZ,
    UNPADDED_METHODS,
    MethodConfig,
    assert_node,
    fixed_seed,
    lag_product,
    pair,
    run,
    snr_for,
)

from cafest import GridSpec
from reference.direct import caf_direct

# A noiseless tone exactly on a node of the grid and of the unpadded bins: the estimate must be that node.

NODE_TEST_LEN = 3000
NODE_TEST_GRID = GridSpec(SAMPLE_RATE_HZ, -10e3, 10e3, 10.0)


@pytest.mark.parametrize("shift", [0.0, 200.0, 1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_shift_on_node(method, shift):
    s1, s2 = pair("msk", NODE_TEST_LEN, shift=shift, snr_db=snr_for(method), seed=fixed_seed(3, int(shift)))
    r = run(method, s1, s2, NODE_TEST_GRID)
    # every shift is a node of the 10 Hz grid and of the 200 Hz bins
    assert_node(method, r, s1, s2, shift, NODE_TEST_GRID.f_max)


# A noiseless tone between nodes (N = 500, offsets -0.45 .. 0.45 bin).

BETWEEN_LEN = 500
BETWEEN_BIN_HZ = SAMPLE_RATE_HZ / BETWEEN_LEN
BETWEEN_GRID = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)
OFFSETS_IN_BINS = np.round(np.arange(-0.45, 0.4501, 0.05), 2)
BLOCK_DECIM_D4 = MethodConfig("block-decim-d4", "block-decim", "grid", {"d": 4})  # 500 is not a multiple of 8
GRID_METHODS_BETWEEN = [method for method in GRID_METHODS if method.id != "block-decim-d8"] + [BLOCK_DECIM_D4]


def _shifts():
    return [(3.0 + d) * BETWEEN_BIN_HZ for d in OFFSETS_IN_BINS]


def _est_curve(method, tag):
    out = []
    for i, f0 in enumerate(_shifts()):
        s1, s2 = pair("msk", BETWEEN_LEN, shift=f0, snr_db=snr_for(method), seed=fixed_seed(4, i))
        out.append(run(method, s1, s2, BETWEEN_GRID, **({"k": 1} if method.id == "fft-unpadded" else {})).f_hat)
    f = np.array(out)
    return f


def _nearest_node(g: GridSpec, f: float) -> float:
    return g.f_min + g.df * round((f - g.f_min) / g.df)


@pytest.mark.parametrize("method", GRID_METHODS_BETWEEN, ids=repr)
def test_between_nodes_grid_methods_return_the_nearest_node(method):
    f = _est_curve(method, "grid")
    # |A(f)| is a Dirichlet kernel centred on the tone and df is far below the bin: the nearest node is the largest
    nearest = np.array([_nearest_node(BETWEEN_GRID, s) for s in _shifts()])
    assert np.max(np.abs(f - nearest)) <= ex.EPS * BETWEEN_GRID.f_max


def _bins(delta, n):
    """DFT bins -1, 0, +1 of a unit tone `delta` bins above bin 0, taken from np.fft.fft."""
    spectrum = np.fft.fft(np.exp(2j * np.pi * delta * np.arange(n) / n))
    return spectrum[-1], spectrum[0], spectrum[1]


def test_fft_unpadded_between_nodes_returns_the_nearest_bin():
    method = UNPADDED_METHODS[0]
    f = _est_curve(method, "unpadded")
    nearest = np.array([round(s / BETWEEN_BIN_HZ) * BETWEEN_BIN_HZ for s in _shifts()])
    assert np.max(np.abs(f - nearest)) <= ex.EPS * BETWEEN_GRID.f_max


@pytest.mark.parametrize("method", UNPADDED_METHODS[1:], ids=repr)
def test_three_bin_curves_equal_independent_closed_form(method):
    f = _est_curve(method, "unpadded")
    bins = [_bins(d, BETWEEN_LEN) for d in OFFSETS_IN_BINS]
    theory = np.array([ex.three_bin_offsets(*b, BETWEEN_LEN)[method.id] for b in bins])
    # rounding in both computations plus the subtraction (f - 3 bin) / bin
    bound = (
        2 * np.array([ex.offset_error_bounds(*b, BETWEEN_LEN)[method.id] for b in bins]) + ex.EPS * f / BETWEEN_BIN_HZ
    )
    err_pkg = (f - np.array(_shifts())) / BETWEEN_BIN_HZ
    err_theory = theory - OFFSETS_IN_BINS
    # expected curves: the textbook formulas applied to the bins of the tone (no cafest code)
    off = np.abs(OFFSETS_IN_BINS) > 0  # delta = 0 is an exact node: the log-parabola sees rounding noise there
    keep = off if method.id == "three-bin-logparabola" else np.ones_like(off)
    assert np.all(np.abs((f - 3 * BETWEEN_BIN_HZ) / BETWEEN_BIN_HZ - theory)[keep] <= bound[keep])
    if method.id == "three-bin-logparabola":
        # the neighbours of an exact tone are rounding noise: only |offset| < 0.5 bin is guaranteed
        assert np.isfinite(err_pkg[~off][0]) and abs(err_pkg[~off][0]) < 0.5
    if method.id == "parabolic-interp":
        # the parabola is biased, but better than the nearest bin (worst error max |delta|)
        assert 0.0 < np.max(np.abs(err_theory)) < np.max(np.abs(OFFSETS_IN_BINS))
    else:
        parabola = np.array([ex.three_bin_offsets(*b, BETWEEN_LEN)["parabolic-interp"] for b in bins]) - OFFSETS_IN_BINS
        # the other formulas have a smaller worst-case bias than the parabola
        assert np.max(np.abs(err_theory[keep])) < np.max(np.abs(parabola))


@pytest.mark.parametrize("method", PARABOLA_ON_GRID_METHODS, ids=repr)
def test_parabola_on_fine_grid_equals_independent_parabola(method):
    f = _est_curve(method, "parabola_on_grid")
    f0 = np.array(_shifts())
    exp, bound = [], []
    for x in f0:
        j = np.round(x / BETWEEN_GRID.df) * BETWEEN_GRID.df
        nodes = j + BETWEEN_GRID.df * np.array([-1.0, 0.0, 1.0])
        # |A| of the tone at the three nodes, by the direct sum
        y = [abs(np.sum(np.exp(2j * np.pi * (x - fn) * np.arange(BETWEEN_LEN) / SAMPLE_RATE_HZ))) for fn in nodes]
        exp.append(j + ex.three_bin_offsets(*y, BETWEEN_LEN)["parabolic-interp"] * BETWEEN_GRID.df)
        bound.append(
            2 * BETWEEN_GRID.df * ex.offset_error_bounds(*y, BETWEEN_LEN)["parabolic-interp"]
            + ex.EPS * BETWEEN_GRID.f_max
        )
    assert np.all(np.abs(f - np.array(exp)) <= np.array(bound))
    # interpolation must beat the plain grid (half a step)
    assert np.max(np.abs(np.array(exp) - f0)) < BETWEEN_GRID.df / 2


@pytest.mark.parametrize("method", HIERARCHICAL_METHODS, ids=repr)
def test_between_nodes_hierarchical(method):
    f = _est_curve(method, "hierarchical")
    # the nearest fine node is at most half a step away
    assert np.max(np.abs(f - np.array(_shifts()))) <= ex.REFINE_STEP_HZ / 2 + ex.EPS * BETWEEN_GRID.f_max


@pytest.mark.parametrize("method", PSEUDO_SPECTRUM_METHODS, ids=repr)
def test_between_nodes_pseudo_spectrum_methods(method):
    for i, f0 in enumerate(_shifts()):
        s1, s2 = pair("msk", BETWEEN_LEN, shift=f0, snr_db=snr_for(method), seed=fixed_seed(4, i))
        r = run(method, s1, s2, BETWEEN_GRID)
        assert_node(method, r, s1, s2, f0, BETWEEN_GRID.f_max)


# Delay and shift together in mode B (fs = 250 kHz, delay of 8 bits, shift on and between bins).

SAMPLE_RATE_LOW_HZ = 250e3
DELAY_SHIFT_LEN = 5000
DELAY_SHIFT_GRID = GridSpec(SAMPLE_RATE_LOW_HZ, 0.0, 10e3, 10.0)
DELAY_SAMPLES = 208  # 8 bits at 9600 bit/s and 250 kHz is 208.33 samples; an integer lag is needed
LAG_MARGIN = 300


def _expected_frequency(method: MethodConfig, s1, s2, tau: int, shift: float, diagnostics: dict) -> tuple[float, float]:
    """(expected f_hat, allowed deviation) of a non-pseudo-spectrum method at lag tau.

    Grid methods: the node with the largest |A| of the direct sum. Interpolators: their formula applied to bins from
    np.fft.fft, or to values of the direct sum for the parabola on a grid.
    """
    x = lag_product(s1, s2, tau)
    bin_hz = SAMPLE_RATE_LOW_HZ / DELAY_SHIFT_LEN
    if method.family in ("grid", "hierarchical"):
        # the node with the largest |A| of the direct sum at this lag (it may differ from the true lag)
        nodes = ex.fine_nodes(diagnostics) if method.family == "hierarchical" else DELAY_SHIFT_GRID.freqs()
        a = np.abs(caf_direct(s1, s2, nodes, SAMPLE_RATE_LOW_HZ, tau))
        return float(nodes[int(np.argmax(a))]), ex.EPS * DELAY_SHIFT_GRID.f_max
    if method.family == "parabola_on_grid":
        j = _nearest_node(DELAY_SHIFT_GRID, shift)
        nodes = j + DELAY_SHIFT_GRID.df * np.array([-1.0, 0.0, 1.0])
        y = [abs(caf_direct(s1, s2, np.array([fn]), SAMPLE_RATE_LOW_HZ, tau)[0]) for fn in nodes]
        return (
            j + ex.three_bin_offsets(*y, DELAY_SHIFT_LEN)["parabolic-interp"] * DELAY_SHIFT_GRID.df,
            2 * DELAY_SHIFT_GRID.df * ex.offset_error_bounds(*y, DELAY_SHIFT_LEN)["parabolic-interp"]
            + ex.EPS * DELAY_SHIFT_GRID.f_max,
        )
    k, rm, r0, rp = ex.peak_bins(x)
    f_bin = np.fft.fftfreq(DELAY_SHIFT_LEN, 1 / SAMPLE_RATE_LOW_HZ)[k]
    if method.id == "fft-unpadded":
        return f_bin, ex.EPS * DELAY_SHIFT_GRID.f_max
    if method.id == "three-bin-logparabola" and min(abs(rm), abs(rp)) < ex.EPS * abs(r0) * DELAY_SHIFT_LEN:
        # exact-node tone: only |offset| < 0.5 bin is guaranteed
        return f_bin, 0.5 * bin_hz
    off = ex.three_bin_offsets(rm, r0, rp, DELAY_SHIFT_LEN)[method.id]
    bound = (
        2 * ex.offset_error_bounds(rm, r0, rp, DELAY_SHIFT_LEN)[method.id] * bin_hz + ex.EPS * DELAY_SHIFT_GRID.f_max
    )
    return f_bin + off * bin_hz, bound


def _lag_of_unpadded_maximum(s1, s2, fs, n, lo, hi):
    """Lag of the largest unpadded DFT magnitude in the band, in plain NumPy."""
    f = np.fft.fftfreq(n, 1 / fs)
    band = (f >= 0) & (f <= 10e3)
    vals = [np.abs(np.fft.fft(s2[t : t + n] * np.conj(s1))[band]).max() for t in range(lo, hi + 1)]
    return lo + int(np.argmax(vals))


@pytest.mark.parametrize("shift", [5000.0, 5123.4])
@pytest.mark.parametrize("mod", ["psk2", "msk"])
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_delay_and_shift_together(method, mod, shift):
    s1, s2 = pair(
        mod,
        DELAY_SHIFT_LEN,
        delay=DELAY_SAMPLES,
        shift=shift,
        snr_db=snr_for(method),
        seed=fixed_seed(5, int(shift)),
        fs=SAMPLE_RATE_LOW_HZ,
        ext=LAG_MARGIN,
    )
    r = run(method, s1, s2, DELAY_SHIFT_GRID, mode="B", lags=(0, 2 * LAG_MARGIN))
    flat_peak = mod == "msk" and shift == 5123.4 and method.family != "grid"
    if flat_peak:
        # MSK has 26 samples per bit here: the unpadded lag curve is flat, so the lag must match the independent
        # search, not the true lag
        assert r.tau_hat == _lag_of_unpadded_maximum(s1, s2, SAMPLE_RATE_LOW_HZ, DELAY_SHIFT_LEN, 0, 2 * LAG_MARGIN)
    else:
        assert r.tau_hat == DELAY_SAMPLES + LAG_MARGIN
    if method.family == "pseudo_spectrum":
        assert_node(method, r, s1, s2, shift, DELAY_SHIFT_GRID.f_max, lag=r.tau_hat, fs=SAMPLE_RATE_LOW_HZ)
        return
    expected, bound = _expected_frequency(method, s1, s2, int(r.tau_hat), shift, r.diagnostics)
    assert abs(r.f_hat - expected) <= bound, (method.id, r.f_hat, expected, bound)

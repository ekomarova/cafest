"""Frequency-shift recovery without noise: on grid nodes, between nodes, and delay + shift together."""

from __future__ import annotations

import expected_values as ex
import numpy as np
import pytest
from sanity_common import (
    ALL,
    FS,
    GRID,
    HIER,
    PARAB_GRID,
    SPEC,
    UNPADDED,
    M,
    assert_node,
    lag_product,
    pair,
    record,
    run,
    seed,
    snr_for,
)

from cafest import GridSpec
from reference.direct import caf_direct

# Noiseless tone whose shift is exactly a node of the grid and of the unpadded bins: the estimate must be that node.

N3 = 3000
G3 = GridSpec(FS, -10e3, 10e3, 10.0)


@pytest.mark.parametrize("shift", [0.0, 200.0, 1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_shift_on_node(m, shift):
    s1, s2 = pair("msk", N3, shift=shift, snr_db=snr_for(m), sd=seed(3, int(shift)))
    r = run(m, s1, s2, G3)
    # all shifts are nodes of the 10 Hz grid and of the 200 Hz unpadded bins, so the peak is exact (bounds: see
    # sanity_common.assert_node)
    assert_node(m, r, s1, s2, shift, G3.f_max)


# Noiseless tone between nodes (N = 500, offsets -0.45 .. 0.45 bin): grid methods return the node nearest to the tone,
# the interpolators follow the textbook formulas applied to the DFT bins of the tone.

N4 = 500
BIN4 = FS / N4
G4 = GridSpec(FS, 0.0, 10e3, 100.0)
DELTAS = np.round(np.arange(-0.45, 0.4501, 0.05), 2)
BLOCK_D4 = M("block-decim-d4", "block-decim", "grid", {"d": 4})  # 500 is not a multiple of 8
GRID_N4 = [m for m in GRID if m.id != "block-decim-d8"] + [BLOCK_D4]


def _shifts():
    return [(3.0 + d) * BIN4 for d in DELTAS]


def _est_curve(m, tag):
    out = []
    for i, f0 in enumerate(_shifts()):
        s1, s2 = pair("msk", N4, shift=f0, snr_db=snr_for(m), sd=seed(4, i))
        out.append(run(m, s1, s2, G4, **({"k": 1} if m.id == "fft-unpadded" else {})).f_hat)
    f = np.array(out)
    record(f"bias-curve-{tag}", m.id, {"delta": DELTAS, "err_bins": (f - np.array(_shifts())) / BIN4})
    return f


def _nearest_node(g: GridSpec, f: float) -> float:
    return g.f_min + g.df * round((f - g.f_min) / g.df)


@pytest.mark.parametrize("m", GRID_N4, ids=repr)
def test_between_nodes_grid_methods_return_the_nearest_node(m):
    f = _est_curve(m, "grid")
    # |A(f)| of a tone is a Dirichlet kernel centred on the tone, decreasing over the main lobe (df is far below the
    # bin), so the largest node is the one nearest to the tone
    nearest = np.array([_nearest_node(G4, s) for s in _shifts()])
    assert np.max(np.abs(f - nearest)) <= ex.EPS * G4.f_max


def _bins(delta, n):
    """DFT bins -1, 0, +1 of a unit tone `delta` bins above bin 0, from np.fft.fft of the tone itself (no formula)."""
    spectrum = np.fft.fft(np.exp(2j * np.pi * delta * np.arange(n) / n))
    return spectrum[-1], spectrum[0], spectrum[1]


def test_fft_unpadded_between_nodes_returns_the_nearest_bin():
    m = UNPADDED[0]
    f = _est_curve(m, "unpadded")
    nearest = np.array([round(s / BIN4) * BIN4 for s in _shifts()])
    assert np.max(np.abs(f - nearest)) <= ex.EPS * G4.f_max


@pytest.mark.parametrize("m", UNPADDED[1:], ids=repr)
def test_three_bin_curves_equal_independent_closed_form(m):
    f = _est_curve(m, "unpadded")
    bins = [_bins(d, N4) for d in DELTAS]
    theory = np.array([ex.three_bin_offsets(*b, N4)[m.id] for b in bins])
    # rounding in the package and in the independent bins, plus the subtraction (f - 3 bin) / bin
    bound = 2 * np.array([ex.offset_error_bounds(*b, N4)[m.id] for b in bins]) + ex.EPS * f / BIN4
    err_pkg = (f - np.array(_shifts())) / BIN4
    err_theory = theory - DELTAS
    # Expected curves: the three DFT bins of a unit tone (np.fft.fft, see _bins) put into the textbook interpolator
    # formulas (expected_values.three_bin_offsets), without any cafest code
    off = np.abs(DELTAS) > 0  # delta = 0 is an exact node: the log-parabola sees rounding noise there
    keep = off if m.id == "three-bin-logparabola" else np.ones_like(off)
    assert np.all(np.abs((f - 3 * BIN4) / BIN4 - theory)[keep] <= bound[keep])
    if m.id == "three-bin-logparabola":
        # neighbours of an exact tone are rounding noise; the formula only guarantees |offset| < 0.5 bin
        assert np.isfinite(err_pkg[~off][0]) and abs(err_pkg[~off][0]) < 0.5
    record("interpolation-max-error-bins", m.id, float(np.max(np.abs(err_pkg))))
    if m.id == "parabolic-interp":
        # parabola on |A| of a rectangular-window spectrum is biased (nonzero error) yet better than the nearest bin,
        # whose worst error on this delta set is max |delta|
        assert 0.0 < np.max(np.abs(err_theory)) < np.max(np.abs(DELTAS))
    else:
        parabola = np.array([ex.three_bin_offsets(*b, N4)["parabolic-interp"] for b in bins]) - DELTAS
        # every other three-bin formula has a smaller worst-case bias than the parabola on this set
        assert np.max(np.abs(err_theory[keep])) < np.max(np.abs(parabola))


@pytest.mark.parametrize("m", PARAB_GRID, ids=repr)
def test_parabola_on_fine_grid_equals_independent_parabola(m):
    f = _est_curve(m, "parab_grid")
    f0 = np.array(_shifts())
    exp, bound = [], []
    for x in f0:
        j = np.round(x / G4.df) * G4.df
        nodes = j + G4.df * np.array([-1.0, 0.0, 1.0])
        # |A| of the unit tone at the three nodes: plain sum of the definition, no closed form
        y = [abs(np.sum(np.exp(2j * np.pi * (x - fn) * np.arange(N4) / FS))) for fn in nodes]
        exp.append(j + ex.three_bin_offsets(*y, N4)["parabolic-interp"] * G4.df)
        bound.append(2 * G4.df * ex.offset_error_bounds(*y, N4)["parabolic-interp"] + ex.EPS * G4.f_max)
    assert np.all(np.abs(f - np.array(exp)) <= np.array(bound))
    # interpolation must beat the quantisation of the plain grid (half a step)
    assert np.max(np.abs(np.array(exp) - f0)) < G4.df / 2


@pytest.mark.parametrize("m", HIER, ids=repr)
def test_between_nodes_hierarchical(m):
    f = _est_curve(m, "hier")
    # the fine grid has step REFINE_STEP_HZ: the nearest fine node is at most half a step away
    assert np.max(np.abs(f - np.array(_shifts()))) <= ex.REFINE_STEP_HZ / 2 + ex.EPS * G4.f_max


@pytest.mark.parametrize("m", SPEC, ids=repr)
def test_between_nodes_pseudo_spectrum_methods(m):
    for i, f0 in enumerate(_shifts()):
        s1, s2 = pair("msk", N4, shift=f0, snr_db=snr_for(m), sd=seed(4, i))
        r = run(m, s1, s2, G4)
        assert_node(m, r, s1, s2, f0, G4.f_max)


# Delay and shift recovered together in mode B (fs = 250 kHz, delay of 8 bits, shift 5 kHz and a shift between bins).

FS5 = 250e3
N5 = 5000
G5 = GridSpec(FS5, 0.0, 10e3, 10.0)
DELAY5 = 208  # 8 bits at 9600 bit/s and 250 kHz is 208.33 samples; an integer lag is needed
EXT5 = 300


def _expected_frequency(m: M, s1, s2, tau: int, shift: float, diagnostics: dict) -> tuple[float, float]:
    """(expected f_hat, allowed deviation) of a non-pseudo-spectrum method for a tone `shift` at lag tau.

    The tone at lag tau fills only part of the frame, but |A(f)| stays a Dirichlet kernel centred on the tone, so
    grid methods return the node nearest to it. The unpadded family and the parabola on a grid apply their formula to
    the DFT bins / grid values of the product signal at this lag, which are recomputed here from np.fft.fft and the
    direct sum of the definition.
    """
    x = lag_product(s1, s2, tau)
    bin_hz = FS5 / N5
    if m.family in ("grid", "hier"):
        # node with the largest |A| of the direct sum of the definition at this lag (the lag may differ from the true
        # one where the lag curve is flat, and then the tone is no longer exact): same nodes as the method's own grid
        nodes = ex.fine_nodes(diagnostics) if m.family == "hier" else G5.freqs()
        a = np.abs(caf_direct(s1, s2, nodes, FS5, tau))
        return float(nodes[int(np.argmax(a))]), ex.EPS * G5.f_max
    if m.family == "parab_grid":
        j = _nearest_node(G5, shift)
        nodes = j + G5.df * np.array([-1.0, 0.0, 1.0])
        y = [abs(caf_direct(s1, s2, np.array([fn]), FS5, tau)[0]) for fn in nodes]
        return (
            j + ex.three_bin_offsets(*y, N5)["parabolic-interp"] * G5.df,
            2 * G5.df * ex.offset_error_bounds(*y, N5)["parabolic-interp"] + ex.EPS * G5.f_max,
        )
    k, rm, r0, rp = ex.peak_bins(x)
    f_bin = np.fft.fftfreq(N5, 1 / FS5)[k]
    if m.id == "fft-unpadded":
        return f_bin, ex.EPS * G5.f_max
    if m.id == "three-bin-logparabola" and min(abs(rm), abs(rp)) < ex.EPS * abs(r0) * N5:
        # exact-node tone: log-parabola is undefined, only |offset| < 0.5 bin is guaranteed
        return f_bin, 0.5 * bin_hz
    off = ex.three_bin_offsets(rm, r0, rp, N5)[m.id]
    bound = 2 * ex.offset_error_bounds(rm, r0, rp, N5)[m.id] * bin_hz + ex.EPS * G5.f_max
    return f_bin + off * bin_hz, bound


def _lag_of_unpadded_maximum(s1, s2, fs, n, lo, hi):
    """Independent (plain NumPy) lag of the maximum of |N-point DFT of s2[tau:tau+n] conj(s1)| over bins in [0, 10
    kHz]."""
    f = np.fft.fftfreq(n, 1 / fs)
    band = (f >= 0) & (f <= 10e3)
    vals = [np.abs(np.fft.fft(s2[t : t + n] * np.conj(s1))[band]).max() for t in range(lo, hi + 1)]
    return lo + int(np.argmax(vals))


@pytest.mark.parametrize("shift", [5000.0, 5123.4])
@pytest.mark.parametrize("mod", ["psk2", "msk"])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_delay_and_shift_together(m, mod, shift):
    s1, s2 = pair(mod, N5, delay=DELAY5, shift=shift, snr_db=snr_for(m), sd=seed(5, int(shift)), fs=FS5, ext=EXT5)
    r = run(m, s1, s2, G5, mode="B", lags=(0, 2 * EXT5))
    flat_peak = mod == "msk" and shift == 5123.4 and m.family != "grid"
    if flat_peak:
        # MSK at fs = 250 kHz has 26 samples per bit: the lag curve of the unpadded stage is flat and the scalloping
        # of an off-bin tone moves its maximum; the two-stage methods must agree with the independent unpadded search,
        # not with the true lag
        assert r.tau_hat == _lag_of_unpadded_maximum(s1, s2, FS5, N5, 0, 2 * EXT5)
    else:
        assert r.tau_hat == DELAY5 + EXT5
    if m.family == "spec":
        assert_node(m, r, s1, s2, shift, G5.f_max, lag=r.tau_hat, fs=FS5)
        return
    expected, bound = _expected_frequency(m, s1, s2, int(r.tau_hat), shift, r.diagnostics)
    assert abs(r.f_hat - expected) <= bound, (m.id, r.f_hat, expected, bound)

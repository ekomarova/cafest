"""Frequency-shift recovery without noise: on grid nodes, between nodes, and delay + shift together."""

from __future__ import annotations

import numpy as np
import pytest
from sanity_common import ALL, FS, GRID, HIER, PARAB_GRID, SPEC, UNPADDED, M, pair, record, run, seed, snr_for, tol_hz

from cafest import GridSpec

# Noiseless tone whose shift is exactly a node of the grid and of the unpadded bins: the estimate must be that node.

N3 = 3000
G3 = GridSpec(FS, -10e3, 10e3, 10.0)
BIN3 = FS / N3  # 200 Hz


@pytest.mark.parametrize("shift", [0.0, 200.0, 1000.0, 5000.0, 9000.0])
@pytest.mark.parametrize("m", ALL, ids=repr)
def test_shift_on_node(m, shift):
    s1, s2 = pair("msk", N3, shift=shift, snr_db=snr_for(m), sd=seed(3, int(shift)))
    r = run(m, s1, s2, G3)
    # all shifts are nodes of the 10 Hz grid and of the 200 Hz unpadded bins, so the peak is exact (tolerances: see
    # tol_hz)
    assert abs(r.f_hat - shift) <= tol_hz(m, BIN3)


# Noiseless tone between nodes (N = 500, offsets -0.45 .. 0.45 bin): error of the plain grid methods, and bias curves of
# the interpolators
# compared with closed forms.

N4 = 500
BIN4 = FS / N4  # 1200 Hz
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


@pytest.mark.parametrize("m", GRID_N4, ids=repr)
def test_between_nodes_grid_methods_within_half_step(m):
    f = _est_curve(m, "grid")
    # a grid method returns the nearest node: error at most half the step
    assert np.max(np.abs(f - np.array(_shifts()))) <= G4.df / 2 + 1e-6


def _dirichlet(delta, j, n):
    """Complex DFT sample at bin offset j of a unit tone whose frequency is delta bins above bin 0 (n points)."""
    x = delta - j
    return n + 0j if abs(x) < 1e-12 else (1 - np.exp(2j * np.pi * x)) / (1 - np.exp(2j * np.pi * x / n))


def _theory(delta, n):
    rm, r0, rp = (_dirichlet(delta, j, n) for j in (-1, 0, 1))
    jac = ((rm - rp) / (2 * r0 - rm - rp)).real
    ym, y0, yp = abs(rm), abs(r0), abs(rp)
    lm, l0, lp = np.log([ym, y0, yp])
    return {
        "parabolic-interp": 0.5 * (ym - yp) / (ym - 2 * y0 + yp),
        "three-bin-jacobsen": jac,
        "three-bin-candan": np.tan(np.pi / n) / (np.pi / n) * jac,
        "three-bin-logparabola": 0.5 * (lm - lp) / (lm - 2 * l0 + lp),
    }


def test_fft_unpadded_between_nodes_within_half_bin():
    m = UNPADDED[0]
    f = _est_curve(m, "unpadded")
    # the unpadded method returns the nearest bin: error at most half a bin
    assert np.max(np.abs(f - np.array(_shifts()))) <= BIN4 / 2 + 1e-6


@pytest.mark.parametrize("m", UNPADDED[1:], ids=repr)
def test_three_bin_curves_equal_independent_closed_form(m):
    f = _est_curve(m, "unpadded")
    theory = np.array([_theory(d, N4)[m.id] for d in DELTAS])
    err_pkg = (f - np.array(_shifts())) / BIN4
    # Expected curves come from the closed form of the DFT of a unit tone (Dirichlet kernel), computed in _theory
    # without any cafest code;
    # package and closed form must agree to 1e-9 bin (double precision, sums of 500 terms).
    off = np.abs(DELTAS) > 1e-9  # delta = 0 is an exact node: the log-parabola sees rounding noise there
    assert (
        np.max(np.abs((f - 3 * BIN4) / BIN4 - theory)[off if m.id == "three-bin-logparabola" else slice(None)]) <= 1e-9
    )
    if m.id == "three-bin-logparabola":
        assert abs(err_pkg[~off][0]) <= 0.1
    max_err = float(np.max(np.abs(err_pkg)))
    record("interpolation-max-error-bins", m.id, max_err)
    if m.id == "parabolic-interp":
        # Parabola on |A| of a rectangular-window spectrum: closed-form maximum error 0.2340 bin (estimate 0.0738 for an
        # offset of 0.3);
        # it must be nonzero (the bias is real) and below the 0.45 bin of the plain nearest bin on this delta set.
        assert 0.0 < max_err <= 0.25
        assert max_err < 0.45  # fft-unpadded on the same delta set: max |delta| = 0.45
    elif m.id == "three-bin-jacobsen":
        # Jacobsen: closed-form maximum 4.9e-6 bin at N = 500 (bias ~ 1/N^2); 2e-5 leaves a factor 4.
        assert max_err <= 2e-5
    elif m.id == "three-bin-candan":
        # Candan (bias-corrected Jacobsen): closed-form maximum 1.6e-6 bin; 1e-5 leaves a factor 6.
        assert max_err <= 1e-5
    else:
        # log-parabola is exact only for a Gaussian peak: closed-form maximum 0.166 bin, i.e. only somewhat better than
        # the parabola (0.234).
        assert max_err <= 0.20 and max_err < 0.234


@pytest.mark.parametrize("m", PARAB_GRID, ids=repr)
def test_parabola_on_fine_grid_equals_independent_parabola(m):
    f = _est_curve(m, "parab_grid")
    f0 = np.array(_shifts())
    exp = []
    for x in f0:
        j = np.round(x / G4.df) * G4.df
        y = [
            abs(np.sin(np.pi * N4 * (x - (j + s * G4.df)) / FS) / np.sin(np.pi * (x - (j + s * G4.df)) / FS))
            if abs(x - (j + s * G4.df)) > 1e-9
            else N4
            for s in (-1, 0, 1)
        ]
        exp.append(j + 0.5 * (y[0] - y[2]) / (y[0] - 2 * y[1] + y[2]) * G4.df)
    assert np.max(np.abs(f - np.array(exp))) <= 1e-6
    # on the 100 Hz grid (1/12 bin) the parabola bias is 4.8e-5 bin = 0.058 Hz (independent parabola above), so 0.1 Hz
    assert np.max(np.abs(f - f0)) <= 0.1


@pytest.mark.parametrize("m", HIER, ids=repr)
def test_between_nodes_hierarchical(m):
    f = _est_curve(m, "hier")
    # half of the 0.01 Hz fine step (0.005) plus float noise
    assert np.max(np.abs(f - np.array(_shifts()))) <= 0.006


@pytest.mark.parametrize("m", SPEC, ids=repr)
def test_between_nodes_pseudo_spectrum_methods(m):
    f = _est_curve(m, "spec")
    # pseudo-spectrum peaks on the 0.01 Hz fine grid: see tol_hz in sanity_common
    assert np.max(np.abs(f - np.array(_shifts()))) <= 0.02


# Delay and shift recovered together in mode B (fs = 250 kHz, delay of 8 bits, shift 5 kHz and a shift between bins).

FS5 = 250e3
N5 = 5000
G5 = GridSpec(FS5, 0.0, 10e3, 10.0)
BIN5 = FS5 / N5  # 50 Hz
DELAY5 = 208  # 8 bits at 9600 bit/s and 250 kHz is 208.33 samples; an integer lag is needed


# Tolerance of f_hat for a tone between nodes (fs = 250 kHz, N = 5000, bin 50 Hz, grid step 10 Hz): half the step for
# grid methods (5 Hz);
# half a bin for fft-unpadded (25 Hz); 0.25 bin for the parabola (closed-form maximum 0.234 bin); 0.2 bin for the
# log-parabola
# (closed form 0.166 bin); Jacobsen/Candan 0.001 Hz = 2e-5 bin as in the N = 500 check (the tone fills the whole frame);
# 0.1 Hz for the
# parabola on a fine grid; 0.006 Hz and 0.02 Hz for the 0.01 Hz fine grid (see tol_hz).
def _tol_between(m: M) -> float:
    return {"grid": 5.0 + 1e-6, "parab_grid": 0.1, "hier": 0.006, "spec": 0.02}.get(
        m.family,
        {
            "fft-unpadded": 25.0 + 1e-6,
            "parabolic-interp": 12.5,
            "three-bin-jacobsen": 0.001,
            "three-bin-candan": 0.001,
            "three-bin-logparabola": 10.0,
        }.get(m.id),
    )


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
    s1, s2 = pair(mod, N5, delay=DELAY5, shift=shift, snr_db=snr_for(m), sd=seed(5, int(shift)), fs=FS5, ext=300)
    r = run(m, s1, s2, G5, mode="B", lags=(0, 600))
    flat_peak = mod == "msk" and shift == 5123.4 and m.family != "grid"
    if flat_peak:
        # MSK has ~26 samples per bit: the lag curve of the unpadded coarse stage is flat (0.65% over 2 samples) and the
        # scalloping of an
        # off-bin tone moves its maximum; the two-stage methods must agree with the independent unpadded search, not
        # with the true lag
        # MSK at fs = 250 kHz has 26 samples per bit: the lag curve of the unpadded stage is flat (a 2-sample lag error
        # costs cos(0.12) = 0.993)
        # and scalloping of an off-bin tone moves its maximum (direct DFT: lag 506 beats 508 by 0.65%). The package must
        # agree with the plain search.
        assert r.tau_hat == _lag_of_unpadded_maximum(s1, s2, FS5, N5, 0, 600)
        # 3 samples: the observed 2 plus one for margin (a wrong lag costs under 1% of |A| per 2 samples)
        assert abs(r.tau_hat - (DELAY5 + 300)) <= 3
        # at a wrong lag the tone is no longer exact: 0.25 bin; fft-unpadded returns a bin, so half a bin
        assert abs(r.f_hat - shift) <= (0.5 * BIN5 + 1e-6 if m.id == "fft-unpadded" else 0.25 * BIN5)
        return
    assert r.tau_hat == DELAY5 + 300
    tol = tol_hz(m, BIN5) if shift == 5000.0 else _tol_between(m)
    assert abs(r.f_hat - shift) <= tol

"""three-bin-interp: the standard three-bin interpolation formulas (Jacobsen; Candan 2011), checked by an independent
transcription, by their asymptotics and by the noiseless-bias magnitudes read off the bias plot in Candan 2011
(approximate)."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.methods.three_bin_interp import candan_offset, jacobsen_offset, logparabola_offset
from cafest.signals import SignalSpec, generate

FS = 600e3


def _bins(n, d, k0=3):
    x = np.exp(2j * np.pi * (k0 + d) * np.arange(n) / n)
    r = np.fft.fft(x)
    j = int(np.argmax(np.abs(r)))
    return r[j - 1], r[j], r[j + 1], (k0 + d) - j


def test_formulas_equal_a_literal_transcription_of_the_published_formulas():
    rng = np.random.default_rng(1)
    for _ in range(50):
        rm, r0, rp = rng.standard_normal(3) + 1j * rng.standard_normal(3)
        n = int(rng.integers(4, 2000))
        jac = np.real((rm - rp) / (2 * r0 - rm - rp))  # Jacobsen offset
        can = (
            np.tan(np.pi / n) / (np.pi / n) * np.real((rm - rp) / (2 * r0 - rm - rp))
        )  # Candan offset: Jacobsen scaled by tan(pi/N)/(pi/N)
        assert jacobsen_offset(rm, r0, rp) == pytest.approx(jac, rel=1e-13)
        assert candan_offset(rm, r0, rp, n) == pytest.approx(can, rel=1e-13)


@pytest.mark.parametrize("n", [8, 64, 500])
def test_candan_correction_reduces_the_noiseless_bias(n):
    for d in np.linspace(0.02, 0.48, 12):
        rm, r0, rp, true = _bins(n, d)
        assert abs(candan_offset(rm, r0, rp, n) - true) < abs(jacobsen_offset(rm, r0, rp) - true)


def test_jacobsen_bias_falls_as_one_over_n_squared_and_candan_tends_to_jacobsen():
    b = {}
    for n in (500, 4096):
        rm, r0, rp, true = _bins(n, 0.3)
        b[n] = abs(jacobsen_offset(rm, r0, rp) - true)
    assert b[500] / b[4096] == pytest.approx((4096 / 500) ** 2, rel=0.05)
    assert candan_offset(*_bins(4096, 0.3)[:3], 4096) == pytest.approx(jacobsen_offset(*_bins(4096, 0.3)[:3]), rel=1e-6)


def test_noiseless_bias_magnitudes_for_n8_match_the_plot_in_candan_2011():
    """Read off the noiseless-bias plot of Candan 2011 (N = 8, log axis): Jacobsen ~1e-2..2e-2 for delta 0.25..0.45;
    Candan ~1e-5 at 0.05 and ~5e-3 at 0.45. The values are read by eye, hence the wide bounds."""
    jac = [abs(jacobsen_offset(*_bins(8, d)[:3]) - _bins(8, d)[3]) for d in (0.25, 0.35, 0.45)]
    assert all(5e-3 < v < 3e-2 for v in jac)
    c05 = abs(candan_offset(*_bins(8, 0.05)[:3], 8) - _bins(8, 0.05)[3])
    c45 = abs(candan_offset(*_bins(8, 0.45)[:3], 8) - _bins(8, 0.45)[3])
    assert 1e-6 < c05 < 2e-5 and 2e-3 < c45 < 1e-2


@pytest.mark.parametrize("x0", [-0.4, 0.0, 0.17, 0.45])
def test_log_parabola_is_exact_on_a_gaussian_peak(x0):

    def g(x):
        return np.exp(-0.5 * ((x - x0) / 0.8) ** 2)

    assert logparabola_offset(g(-1.0), g(0.0), g(1.0)) == pytest.approx(x0, abs=1e-12)


@pytest.mark.parametrize("variant,tol_bins", [("jacobsen", 1e-4), ("candan", 1e-5), ("logparabola", 0.2)])
def test_three_bin_interp_through_the_api_noiseless(variant, tol_bins):
    n = 500
    bin_hz = FS / n
    g = GridSpec(FS, 0.0, 10 * bin_hz, 100.0)
    for d in (-0.4, -0.1, 0.2, 0.45):
        shift = bin_hz * (3 + d)
        p = generate(SignalSpec(n=n, shift=shift, delay=0.4), seed=1)
        r = cafest.estimate("three-bin-interp", p.ref, p.rx, g, variant=variant)
        assert abs(r.f_hat - shift) / bin_hz < tol_bins
        assert r.diagnostics["variant"] == variant


def test_three_bin_interp_is_much_better_than_parabolic_interp_on_the_unpadded_spectrum():
    n = 500
    bin_hz = FS / n
    g = GridSpec(FS, 0.0, 10 * bin_hz, 100.0)
    shift = bin_hz * 3.3
    p = generate(SignalSpec(n=n, shift=shift), seed=2)
    e_par = abs(cafest.estimate("parabolic-interp", p.ref, p.rx, g, base="fft-unpadded").f_hat - shift)
    e_can = abs(cafest.estimate("three-bin-interp", p.ref, p.rx, g, variant="candan").f_hat - shift)
    assert e_can < 1e-3 * e_par


def test_bad_variant_is_rejected():
    g = GridSpec(FS, 0.0, 6000.0, 100.0)
    p = generate(SignalSpec(n=500, shift=3000.0), seed=3)
    with pytest.raises(ValueError):
        cafest.estimate("three-bin-interp", p.ref, p.rx, g, variant="nope")

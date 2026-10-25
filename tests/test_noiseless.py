"""Noiseless recovery on nodes and between nodes; parabolic interpolation exactness."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate
from cafest.methods.parabolic_interp import parabolic_offset

FS = 600e3
N = 500


def _est(method, shift, g, **kw):
    p = generate(SignalSpec(n=N, shift=shift, delay=0.4), seed=1)
    return cafest.estimate(method, p.ref, p.rx, g, **kw).f_hat


GRID = GridSpec(FS, 0.0, 4000.0, 100.0)


@pytest.mark.parametrize(
    "method,kw",
    [
        ("fft-zeropad", {}),
        ("czt", {}),
        ("filterbank-overlap-save", {"c": 2}),
        ("filterbank-scipy", {}),
        ("parabolic-interp", {"base": "fft-zeropad"}),
    ],
)
def test_on_node_exact(method, kw):
    for shift in (0.0, 100.0, 1700.0, 4000.0):
        assert abs(_est(method, shift, GRID, **kw) - shift) < 1e-8 + (1e-6 if method == "parabolic-interp" else 0)


@pytest.mark.parametrize(
    "method,kw", [("fft-zeropad", {}), ("czt", {}), ("filterbank-overlap-save", {"c": 2}), ("filterbank-scipy", {})]
)
def test_between_nodes_within_half_step(method, kw):
    for shift in (149.9, 1234.4, 2049.99, 3333.3):
        assert abs(_est(method, shift, GRID, **kw) - shift) <= GRID.df / 2 + 1e-9


def test_interpolation_reduces_error_between_nodes():
    shifts = np.linspace(1010.0, 1090.0, 17)  # all between nodes 1000 and 1100
    e0 = np.array([abs(_est("fft-zeropad", s, GRID) - s) for s in shifts])
    e2 = np.array([abs(_est("parabolic-interp", s, GRID, base="fft-zeropad") - s) for s in shifts])
    assert e0.max() <= GRID.df / 2 + 1e-9
    assert e2.max() < 0.1 * GRID.df and e2.max() < 0.25 * e0.max()


def test_fft_unpadded_nodes_between_bins_and_interpolation():
    k = 1
    bin_hz = FS / (k * N)  # 1200 Hz without zero padding
    g = GridSpec(FS, 0.0, 10 * bin_hz, 100.0)
    for node in (0.0, bin_hz, 5 * bin_hz):
        assert abs(_est("fft-unpadded", node, g, k=k) - node) < 1e-8
    shifts = bin_hz * (3 + np.linspace(-0.45, 0.45, 19))
    e0 = np.array([abs(_est("fft-unpadded", s, g, k=k) - s) for s in shifts])
    e2 = np.array([abs(_est("parabolic-interp", s, g, base="fft-unpadded", k=k) - s) for s in shifts])
    assert e0.max() <= bin_hz / 2 + 1e-9
    # Parabolic interpolation of |A| on a rectangular-window (unpadded) spectrum is biased: measured max ~0.23 bin
    # (an inherent property of parabolic interpolation of |A| on an unpadded, rectangular-window spectrum, which is
    # biased); it is still clearly better than the bin step.
    assert e2.max() < 0.25 * bin_hz and e2.max() < 0.6 * e0.max()


def test_parabolic_interp_on_fft_unpadded_equals_independent_parabolic_estimate():
    bin_hz = FS / N
    g = GridSpec(FS, 0.0, 10 * bin_hz, 100.0)
    for d in (-0.3, 0.1, 0.4):
        shift = bin_hz * (3 + d)
        p = generate(SignalSpec(n=N, shift=shift, delay=0.4), seed=1)
        a = np.abs(np.fft.fft(p.rx * np.conj(p.ref)))
        j = int(np.argmax(a[: N // 2]))
        off = 0.5 * (a[j - 1] - a[j + 1]) / (a[j - 1] - 2 * a[j] + a[j + 1])
        got = cafest.estimate("parabolic-interp", p.ref, p.rx, g, base="fft-unpadded").f_hat
        assert abs(got - bin_hz * (j + off)) < 1e-6


@pytest.mark.parametrize("x0", [-0.49, -0.3, 0.0, 0.123456789, 0.49])
@pytest.mark.parametrize(
    "a,c", [(-1.0, 5.0), (-250.0, 1e6), (-1e-3, 3.0)]
)  # a/c not tiny: the 3-point formula cancels ~eps*c/a
def test_parabolic_offset_exact_on_a_parabola(x0, a, c):

    def y(x):
        return a * (x - x0) ** 2 + c

    assert abs(parabolic_offset(y(-1.0), y(0.0), y(1.0)) - x0) < 1e-12


def test_parabolic_offset_flat_returns_zero():
    assert parabolic_offset(1.0, 1.0, 1.0) == 0.0

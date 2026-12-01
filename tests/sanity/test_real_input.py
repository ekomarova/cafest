"""Real and mixed real/complex input: what each method does with arrays that are not complex envelopes.

A real array is taken as a complex one with zero imaginary part. The CAF is then computed from the definition, but the
data no longer hold one shift: for two real arrays the product rx * conj(ref) is real, so the CAF is mirror symmetric
and has two equal peaks at +shift and -shift; with one real array the product has one tone at +shift and a second term
near 2 * f0, outside the search band. The tests fix the behaviour of every method against independent computations on
the same arrays (the direct CAF sum, np.fft.fft with the textbook interpolation formulas, independent pseudo-spectra).
They do not compare with the shift: for such data the shift is not what a method is supposed to return.
"""

from __future__ import annotations

from functools import cache

import expected_values as ex
import numpy as np
import pytest
from sanity_common import (
    ALL_METHODS,
    GRID_METHODS,
    PSEUDO_SPECTRUM_ORDER,
    SAMPLE_RATE_HZ,
    SIGNED_GRID_10HZ,
    MethodConfig,
    fixed_seed,
    independent_peak,
    lag_product,
    pair,
    run,
)

from reference.block_decim_ref import caf_decimated_ref
from reference.direct import caf_direct

SIGNAL_LEN = 3000
BIN_HZ = SAMPLE_RATE_HZ / SIGNAL_LEN  # 200 Hz
SHIFT_HZ = 9 * BIN_HZ  # 1800 Hz: a node of the 200 Hz bins and of the 10 Hz grid
GRID = SIGNED_GRID_10HZ
# The direct CAF sum over the fine window of `hierarchical` has to stay cheap, so its fine step is coarser than the
# package default (the nodes are taken from the diagnostics, the expectation does not depend on the step).
HIERARCHICAL_STEP_HZ = 0.1

REAL_KINDS = ["real", "real-rx", "real-ref"]  # both arrays real, only rx real, only ref real
MIXED_KINDS = ["real-rx", "real-ref"]
CAF_METHODS = [m for m in GRID_METHODS if m.id != "block-decim-d8"]  # these return the exact CAF on the grid


@cache
def _arrays(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(ref, rx): the same noiseless MSK pair every time, with the real part taken where the kind says."""
    s1, s2 = pair("msk", SIGNAL_LEN, shift=SHIFT_HZ, seed=fixed_seed(20))
    ref = np.ascontiguousarray(s1.real) if kind in ("real", "real-ref") else s1
    rx = np.ascontiguousarray(s2.real) if kind in ("real", "real-rx") else s2
    return ref, rx


@cache
def _direct_caf(kind: str) -> np.ndarray:
    """The CAF of the arrays of this kind on the grid, from the definition (reference/direct.py)."""
    ref, rx = _arrays(kind)
    return caf_direct(ref, rx, GRID.freqs(), SAMPLE_RATE_HZ)


def _near_max(values: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the values within `tol` of the maximum: the maximum and the peaks that tie with it up to rounding."""
    return np.flatnonzero(values >= values.max() - tol)


def _caf_error(method: MethodConfig, ref: np.ndarray, rx: np.ndarray, scale: float, n_out: int) -> float:
    """Rounding bound of one CAF value of `method` (FFT-based or CZT), `n_out` frequencies, values up to `scale`."""
    n = ref.size
    uses_czt = method.name == "czt" or method.params.get("base") == "czt" or method.family == "hierarchical"
    if uses_czt:
        return ex.czt_error(n, n_out, scale)
    return ex.fft_error(n, n_out, np.max(np.abs(ref)) * np.linalg.norm(rx), np.sqrt(n + n_out))


def _pseudo_spectrum_peak(method: MethodConfig, x: np.ndarray, nodes: np.ndarray) -> float:
    """Peak of the independent pseudo-spectrum on the fine nodes.

    capon-burg uses the plain Burg fit like the package; Spectrum's arburg is the independent one. Only where it
    raises (a noise-free tone, whose prediction error is rounding noise) the reference with the package's ridge is used.
    """
    try:
        return ex.pseudo_spectrum_peak(method.name, x, PSEUDO_SPECTRUM_ORDER, nodes, SAMPLE_RATE_HZ)
    except ValueError:
        return independent_peak(method.name, x, PSEUDO_SPECTRUM_ORDER, nodes, SAMPLE_RATE_HZ)


def _unpadded_expected(method: MethodConfig, x: np.ndarray) -> tuple[np.ndarray, float]:
    """f_hat of fft-unpadded and of the three-bin refiners from np.fft.fft and the textbook formulas."""
    n = x.size
    spec = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, 1.0 / SAMPLE_RATE_HZ)
    inband = np.flatnonzero((freqs >= GRID.f_min) & (freqs <= GRID.f_max))
    # two FFT implementations, each with an error of at most n * n * eps per bin
    tops = inband[_near_max(np.abs(spec[inband]), 2 * ex.sum_error(n, n))]
    base_tol = ex.EPS * GRID.f_max
    if method.id == "fft-unpadded":
        return freqs[tops], base_tol
    out, tol = [], base_tol
    for k in tops:
        rm, r0, rp = spec[k - 1], spec[k], spec[(k + 1) % n]
        out.append(freqs[k] + BIN_HZ * ex.three_bin_offsets(rm, r0, rp, n)[method.id])
        tol = max(tol, 2 * BIN_HZ * ex.offset_error_bounds(rm, r0, rp, n)[method.id] + base_tol)
    return np.array(out), tol


def _parabola_on_grid_expected(a: np.ndarray, tops: np.ndarray) -> tuple[np.ndarray, float]:
    """f_hat of parabolic-interp on a fine grid: the parabola through |A| at the nodes around each equal peak."""
    freqs = GRID.freqs()
    base_tol = ex.EPS * GRID.f_max
    out, tol = [], base_tol
    for j in tops:
        rm, r0, rp = a[j - 1], a[j], a[j + 1]
        out.append(freqs[j] + GRID.df * ex.three_bin_offsets(rm, r0, rp, SIGNAL_LEN)["parabolic-interp"])
        bound = ex.offset_error_bounds(rm, r0, rp, SIGNAL_LEN)["parabolic-interp"]
        tol = max(tol, 2 * GRID.df * bound + base_tol)
    return np.array(out), tol


def _acceptable(method: MethodConfig, kind: str, r) -> tuple[np.ndarray, float]:
    """Values f_hat may take and the tolerance, from an independent computation on the same arrays.

    There are several values where the data have equal peaks (the two mirror peaks of two real arrays): which of them
    the method returns is decided by rounding, so every one of them is accepted.
    """
    ref, rx = _arrays(kind)
    freqs = GRID.freqs()
    base_tol = ex.EPS * GRID.f_max
    if method.family == "pseudo_spectrum":
        x = lag_product(np.asarray(ref, dtype=complex), np.asarray(rx, dtype=complex))
        nodes = ex.fine_nodes(r.diagnostics)
        return np.array([_pseudo_spectrum_peak(method, x, nodes)]), ex.REFINE_STEP_HZ + base_tol
    if method.family == "unpadded":
        return _unpadded_expected(method, lag_product(np.asarray(ref, dtype=complex), np.asarray(rx, dtype=complex)))
    if method.family == "hierarchical":
        # the fine window is anchored at the coarse peak, which is one of the equal peaks: search the window itself
        nodes = ex.fine_nodes(r.diagnostics, HIERARCHICAL_STEP_HZ)
        a = np.abs(
            np.concatenate(
                [caf_direct(ref, rx, nodes[i : i + 1000], SAMPLE_RATE_HZ) for i in range(0, nodes.size, 1000)]
            )
        )
        tol = 2 * _caf_error(method, ref, rx, a.max(), nodes.size)
        return nodes[_near_max(a, tol)], HIERARCHICAL_STEP_HZ / 2 + base_tol
    if method.id == "block-decim-d8":
        a = caf_decimated_ref(ref, rx, freqs, SAMPLE_RATE_HZ, 8, (0, 0))[0]
    else:
        a = _direct_caf(kind)
    tops = _near_max(np.abs(a), 2 * _caf_error(method, ref, rx, np.abs(a).max(), freqs.size))
    if method.family == "parabola_on_grid":
        return _parabola_on_grid_expected(a, tops)
    return freqs[tops], base_tol


@pytest.mark.parametrize("kind", REAL_KINDS)
@pytest.mark.parametrize("method", ALL_METHODS, ids=repr)
def test_estimate_equals_an_independent_computation_on_the_same_arrays(method, kind):
    ref, rx = _arrays(kind)
    kw = {"step_hz": HIERARCHICAL_STEP_HZ} if method.family == "hierarchical" else {}
    r = run(method, ref, rx, GRID, **kw)
    assert r.diagnostics["input_copied"] is True  # an array that is not complex128 is converted, and flagged
    expected, tol = _acceptable(method, kind, r)
    assert np.min(np.abs(expected - r.f_hat)) <= tol, (r.f_hat, expected, tol)


@pytest.mark.parametrize("kind", REAL_KINDS)
@pytest.mark.parametrize("method", CAF_METHODS, ids=repr)
def test_caf_of_real_and_mixed_arrays_equals_the_definition(method, kind):
    ref, rx = _arrays(kind)
    r = run(method, ref, rx, GRID, keep_caf=True)
    direct = _direct_caf(kind)
    bound = 2 * _caf_error(method, ref, rx, np.abs(direct).max(), GRID.n_points)
    assert np.max(np.abs(r.caf - direct)) <= bound


@pytest.mark.parametrize("method", CAF_METHODS, ids=repr)
def test_caf_of_two_real_arrays_has_two_equal_peaks_at_plus_and_minus_the_shift(method):
    ref, rx = _arrays("real")
    a = np.abs(run(method, ref, rx, GRID, keep_caf=True).caf)
    tol = 2 * _caf_error(method, ref, rx, a.max(), GRID.n_points)
    # the grid is symmetric about 0, so reversing the axis maps f to -f
    assert np.max(np.abs(a - a[::-1])) <= 2 * tol
    np.testing.assert_allclose(GRID.freqs()[_near_max(a, tol)], [-SHIFT_HZ, SHIFT_HZ], atol=ex.EPS * GRID.f_max)


@pytest.mark.parametrize("kind", MIXED_KINDS)
@pytest.mark.parametrize("method", CAF_METHODS, ids=repr)
def test_caf_with_one_real_array_has_one_peak_at_the_shift_with_its_sign(method, kind):
    ref, rx = _arrays(kind)
    a = np.abs(run(method, ref, rx, GRID, keep_caf=True).caf)
    tol = 2 * _caf_error(method, ref, rx, a.max(), GRID.n_points)
    np.testing.assert_allclose(GRID.freqs()[_near_max(a, tol)], [SHIFT_HZ], atol=ex.EPS * GRID.f_max)

"""Shared pieces of the sanity suite: method catalogue, signal pairs, assertions."""

from __future__ import annotations

from dataclasses import dataclass, field

import expected_values as ex
import numpy as np

import cafest
from cafest import GridSpec
from cafest.pseudospectra import BURG_FALLBACK_RIDGE
from cafest.signals import SignalSpec, generate

SAMPLE_RATE_HZ = 600e3

# Frequency grids shared by the tests: the band is 0 .. 10 kHz (SIGNED: -10 .. 10 kHz), the number is the step.
GRID_1HZ = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 1.0)
GRID_10HZ = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 10.0)
GRID_100HZ = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 100.0)
GRID_250HZ = GridSpec(SAMPLE_RATE_HZ, 0.0, 10e3, 250.0)
SIGNED_GRID_10HZ = GridSpec(SAMPLE_RATE_HZ, -10e3, 10e3, 10.0)
BASE_SEED = 20261022  # any number; keeps these data apart from the data of other tests


def fixed_seed(test_id: int, *case_ids: int) -> list[int]:
    """Fixed entropy for `generate`, different for every test and case, so the data are reproducible.

    A list, not a SeedSequence object: `generate` advances an object it is given.
    """
    return [BASE_SEED, test_id, *case_ids]


@dataclass(frozen=True)
class MethodConfig:
    """One method configuration: id for test names, registry name, parameters, family."""

    id: str
    name: str
    family: str  # grid | unpadded | parabola_on_grid | hierarchical | pseudo_spectrum
    params: dict = field(default_factory=dict, hash=False, compare=False)

    def __repr__(self) -> str:
        return self.id


# Matrix order of capon-burg / capon-sample / music: any order above 2 suffices for one tone.
PSEUDO_SPECTRUM_ORDER = 16

GRID_METHODS = [
    MethodConfig("fft-zeropad", "fft-zeropad", "grid"),
    MethodConfig("czt", "czt", "grid"),
    MethodConfig("filterbank-overlap-save", "filterbank-overlap-save", "grid"),
    MethodConfig("filterbank-scipy", "filterbank-scipy", "grid"),
    MethodConfig("block-decim-d1", "block-decim", "grid", {"d": 1}),
    MethodConfig("block-decim-d8", "block-decim", "grid", {"d": 8}),
]
UNPADDED_METHODS = [
    MethodConfig("fft-unpadded", "fft-unpadded", "unpadded"),
    MethodConfig("parabolic-interp", "parabolic-interp", "unpadded"),
    MethodConfig("three-bin-jacobsen", "three-bin-interp", "unpadded", {"variant": "jacobsen"}),
    MethodConfig("three-bin-candan", "three-bin-interp", "unpadded", {"variant": "candan"}),
    MethodConfig("three-bin-logparabola", "three-bin-interp", "unpadded", {"variant": "logparabola"}),
]
PARABOLA_ON_GRID_METHODS = [
    MethodConfig("parabolic-interp-fft-zeropad", "parabolic-interp", "parabola_on_grid", {"base": "fft-zeropad"}),
    MethodConfig("parabolic-interp-czt", "parabolic-interp", "parabola_on_grid", {"base": "czt"}),
]
# Fine step and window are passed explicitly so the expectations use the same numbers. Test signals hold one tone,
# so music gets nsig = 1.
REFINE_PARAMS = {"step_hz": ex.REFINE_STEP_HZ, "halfwidth_hz": ex.REFINE_HALFWIDTH_HZ}
HIERARCHICAL_METHODS = [MethodConfig("hierarchical", "hierarchical", "hierarchical", dict(REFINE_PARAMS))]
PSEUDO_SPECTRUM_METHODS = [
    MethodConfig("capon-burg", "capon-burg", "pseudo_spectrum", {"order": PSEUDO_SPECTRUM_ORDER, **REFINE_PARAMS}),
    MethodConfig("capon-sample", "capon-sample", "pseudo_spectrum", {"order": PSEUDO_SPECTRUM_ORDER, **REFINE_PARAMS}),
    MethodConfig("music", "music", "pseudo_spectrum", {"order": PSEUDO_SPECTRUM_ORDER, "nsig": 1, **REFINE_PARAMS}),
]
ALL_METHODS = (
    GRID_METHODS + UNPADDED_METHODS + PARABOLA_ON_GRID_METHODS + HIERARCHICAL_METHODS + PSEUDO_SPECTRUM_METHODS
)


def independent_peak(name: str, x: np.ndarray, order: int, nodes: np.ndarray, fs: float) -> float:
    """Peak of the independent pseudo-spectrum of the refining method `name` for a noise-free signal."""
    return ex.pseudo_spectrum_peak(name, x, order, nodes, fs, burg_ridge=BURG_FALLBACK_RIDGE)


def pair(modulation="msk", n=3000, delay=0.0, shift=0.0, phi=0.0, snr_db=None, seed=None, fs=SAMPLE_RATE_HZ, ext=0):
    """(s1, s2): a reference and the same symbols delayed by `delay` samples and shifted by `shift` Hz.

    With ext > 0, s2 has ext extra samples on both sides, so the whole reference overlaps at every lag in 0 .. 2*ext
    and the true lag is delay + ext. Without it the plain CAF sum favours small |lag|.
    """
    seed = fixed_seed(0) if seed is None else seed
    a = generate(SignalSpec(modulation=modulation, fs=fs, n=n, delay=0.0), seed)
    b = generate(
        SignalSpec(modulation=modulation, fs=fs, n=n + 2 * ext, delay=delay + ext, shift=shift, phi=phi, snr_db=snr_db),
        seed,
    )
    return a.ref, b.rx


def run(method: MethodConfig, s1, s2, grid: GridSpec, **kw):
    return cafest.estimate(method.name, s1, s2, grid, **{**method.params, **kw})


def lag_product(s1, s2, lag: int = 0):
    """The product x[k] = s2[k + lag] conj(s1[k]) that the CAF sums at this lag."""
    lag = int(lag)
    return s2[lag : lag + s1.size] * np.conj(s1)


def node_bound_hz(method: MethodConfig, n: int, bin_hz: float, f_max: float) -> float:
    """How far f_hat may be from a tone that sits exactly on a node of the method's own grid.

    Rounding only (expected_values.node_tol_hz); hierarchical adds half a fine step. The log-parabola is undefined
    there (its neighbours are rounding noise) and only guarantees |offset| < 0.5 bin.
    """
    if method.id == "three-bin-logparabola":
        return 0.5 * bin_hz
    base = ex.node_tol_hz(n, bin_hz, f_max)
    return base + (ex.REFINE_STEP_HZ / 2 if method.family == "hierarchical" else 0.0)


def assert_node(
    method: MethodConfig, r, s1, s2, truth: float, f_max: float, lag: int = 0, fs: float = SAMPLE_RATE_HZ
) -> None:
    """f_hat is the tone `truth` that lies exactly on a node of the method's grid.

    Pseudo-spectrum methods have no such node: their peak must be within one fine node of the peak of an independent
    pseudo-spectrum, and no further from the truth than that peak plus one node.
    """
    n, bin_hz = s1.size, fs / s1.size
    if method.family == "pseudo_spectrum":
        x = lag_product(s1, s2, lag)
        f_ind = independent_peak(method.name, x, PSEUDO_SPECTRUM_ORDER, ex.fine_nodes(r.diagnostics), fs)
        slack = ex.REFINE_STEP_HZ + ex.EPS * f_max
        assert abs(r.f_hat - f_ind) <= slack, (r.f_hat, f_ind)
        assert abs(r.f_hat - truth) <= abs(f_ind - truth) + slack, (r.f_hat, f_ind, truth)
        return
    assert np.isfinite(r.f_hat)
    assert abs(r.f_hat - truth) <= node_bound_hz(method, n, bin_hz, f_max), (method.id, r.f_hat, truth)

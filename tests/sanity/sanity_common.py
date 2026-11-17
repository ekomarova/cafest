"""Shared pieces of the sanity suite: method catalogue, signal pairs, tolerances, result recording."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import expected_values as ex
import numpy as np

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

FS = 600e3
RESULTS = Path(__file__).parent / "results" / "last_run.json"
_recorded: dict = {}


def seed(test: int, *idx: int) -> list[int]:
    """Entropy list for SeedSequence. A list (not a SeedSequence object) so every `generate` call starts from a fresh
    state:
    `generate` spawns children from a SeedSequence it is given, which advances that object."""
    return [20261022, test, *idx]


def record(test: str, key: str, value) -> None:
    """Keep a measured number for the report (written at the end of the session)."""
    _recorded.setdefault(test, {})[key] = value


def write_results() -> None:
    RESULTS.parent.mkdir(exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    old = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    old.update(_recorded)
    RESULTS.write_text(json.dumps(old, indent=1, default=conv))


@dataclass(frozen=True)
class M:
    """One method configuration: id for test names, registry name, parameters, family."""

    id: str
    name: str
    family: str  # grid | unpadded | parab_grid | hier | spec
    params: dict = field(default_factory=dict, hash=False, compare=False)

    def __repr__(self) -> str:
        return self.id


# Matrix order for the pseudo-spectrum methods in the noiseless tests: for one tone any order above 2 is enough; the
# frozen
# fractions of N used in the benchmark would only make these tests slow.
SPEC_ORDER = (
    16  # matrix order of capon-burg / capon-sample / music in the noiseless tests (the frozen fractions only cost time)
)

GRID = [
    M("fft-zeropad", "fft-zeropad", "grid"),
    M("czt", "czt", "grid"),
    M("filterbank-overlap-save", "filterbank-overlap-save", "grid"),
    M("filterbank-scipy", "filterbank-scipy", "grid"),
    M("block-decim-d1", "block-decim", "grid", {"d": 1}),
    M("block-decim-d8", "block-decim", "grid", {"d": 8}),
]
UNPADDED = [
    M("fft-unpadded", "fft-unpadded", "unpadded"),
    M("parabolic-interp", "parabolic-interp", "unpadded"),
    M("three-bin-jacobsen", "three-bin-interp", "unpadded", {"variant": "jacobsen"}),
    M("three-bin-candan", "three-bin-interp", "unpadded", {"variant": "candan"}),
    M("three-bin-logparabola", "three-bin-interp", "unpadded", {"variant": "logparabola"}),
]
PARAB_GRID = [
    M("parabolic-interp-fft-zeropad", "parabolic-interp", "parab_grid", {"base": "fft-zeropad"}),
    M("parabolic-interp-czt", "parabolic-interp", "parab_grid", {"base": "czt"}),
]
# The refining methods get the fine step and window explicitly: the expectations (half a step, the fine nodes of the
# independent pseudo-spectra) are computed from these same two numbers. Every test signal holds one tone, so music is
# told nsig = 1.
REFINE = {"step_hz": ex.REFINE_STEP_HZ, "halfwidth_hz": ex.REFINE_HALFWIDTH_HZ}
HIER = [M("hierarchical", "hierarchical", "hier", dict(REFINE))]
SPEC = [
    M("capon-burg", "capon-burg", "spec", {"order": SPEC_ORDER, **REFINE}),
    M("capon-sample", "capon-sample", "spec", {"order": SPEC_ORDER, **REFINE}),
    M("music", "music", "spec", {"order": SPEC_ORDER, "nsig": 1, **REFINE}),
]
ALL = GRID + UNPADDED + PARAB_GRID + HIER + SPEC
# 100 dB stands for 'no noise': the Burg form divides by the prediction-error power (a noise-free tone gives a division
# by zero).
SPEC_SNR_DB = 100.0  # "noiseless" for the pseudo-spectrum methods (the Burg form divides by the prediction-error power)


def snr_for(m: M, snr_db=None):
    return SPEC_SNR_DB if (m.family == "spec" and snr_db is None) else snr_db


def pair(modulation="msk", n=3000, delay=0.0, shift=0.0, phi=0.0, snr_db=None, sd=None, fs=FS, ext=0):
    """(s1, s2): s1 undelayed reference of n samples, s2 the same symbols delayed by `delay` samples and shifted by
    `shift` Hz.

    ext > 0: s2 has n + 2*ext samples and starts ext samples earlier than s1, so every lag in 0 .. 2*ext sees the whole
    reference (no loss of overlap); the true lag is then delay + ext. Without it the plain CAF sum favours small |lag|
    because a lag with a longer overlap adds terms (MSK samples are correlated over many samples).
    """
    sd = seed(0) if sd is None else sd
    a = generate(SignalSpec(modulation=modulation, fs=fs, n=n, delay=0.0), sd)
    b = generate(
        SignalSpec(modulation=modulation, fs=fs, n=n + 2 * ext, delay=delay + ext, shift=shift, phi=phi, snr_db=snr_db),
        sd,
    )
    return a.ref, b.rx


def run(m: M, s1, s2, grid: GridSpec, **kw):
    return cafest.estimate(m.name, s1, s2, grid, **{**m.params, **kw})


def lag_product(s1, s2, lag: int = 0):
    """x[k] = s2[k + lag] conj(s1[k]) for k < len(s1): the product the CAF sums at this lag."""
    lag = int(lag)
    return s2[lag : lag + s1.size] * np.conj(s1)


def node_bound_hz(m: M, n: int, bin_hz: float, f_max: float) -> float:
    """How far f_hat of a method may be from a tone that sits exactly on a node of the method's own grid.

    grid / unpadded / parabola on a grid: arithmetic of the node and the interpolation offset of an exact tone
    (expected_values.node_tol_hz). hierarchical: the fine grid is anchored at the coarse peak, so half a fine step more.
    log-parabola: the neighbours of an exact tone are rounding noise, whose logarithm is arbitrary; the formula then
    only guarantees |offset| < 0.5 bin (both neighbours are below the centre, offset = (b - a) / (2 (a + b)) with a, b
    > 0).
    """
    if m.id == "three-bin-logparabola":
        return 0.5 * bin_hz
    base = ex.node_tol_hz(n, bin_hz, f_max)
    return base + (ex.REFINE_STEP_HZ / 2 if m.family == "hier" else 0.0)


def assert_node(m: M, r, s1, s2, truth: float, f_max: float, lag: int = 0, fs: float = FS) -> None:
    """f_hat of method m is the tone `truth` that lies exactly on a node of its grid.

    Pseudo-spectrum methods have no node to hit: their peak is compared with the peak of an independent
    pseudo-spectrum (expected_values.pseudo_spectrum_peak) on the same fine nodes: at most one node apart, and no
    further from the truth than the independent peak plus one node.
    """
    n, bin_hz = s1.size, fs / s1.size
    if m.family == "spec":
        x = lag_product(s1, s2, lag)
        f_ind = ex.pseudo_spectrum_peak(m.name, x, SPEC_ORDER, ex.fine_nodes(r.diagnostics), fs)
        slack = ex.REFINE_STEP_HZ + ex.EPS * f_max
        assert abs(r.f_hat - f_ind) <= slack, (r.f_hat, f_ind)
        assert abs(r.f_hat - truth) <= abs(f_ind - truth) + slack, (r.f_hat, f_ind, truth)
        return
    assert np.isfinite(r.f_hat)
    assert abs(r.f_hat - truth) <= node_bound_hz(m, n, bin_hz, f_max), (m.id, r.f_hat, truth)

"""Shared pieces of the sanity suite: method catalogue, signal pairs, tolerances, result recording."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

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
HIER = [M("hierarchical", "hierarchical", "hier")]
SPEC = [
    M("capon-burg", "capon-burg", "spec", {"order": SPEC_ORDER}),
    M("capon-sample", "capon-sample", "spec", {"order": SPEC_ORDER}),
    M("music", "music", "spec", {"order": SPEC_ORDER}),
]
ALL = GRID + UNPADDED + PARAB_GRID + HIER + SPEC
# 100 dB stands for 'no noise': the Burg form divides by the prediction-error power (a noise-free tone gives a division
# by zero).
# At 100 dB the tone bound is 4.5e-5 Hz (N = 3000), far below every tolerance used here.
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


def tol_hz(m: M, bin_hz: float) -> float:
    """Tolerance of f_hat for a tone exactly on a node of the method's own grid.

    1e-6 Hz: grid nodes f_min + k df are exact to ~1e-9 Hz, and the interpolation offsets of an exact-node tone are
    ~1e-13 bin.
    Pseudo-spectrum methods: 0.02 Hz = half of the 0.01 Hz fine step (0.005) plus 0.015 for the peak shape at 100 dB.
    The log-parabola on an exact node sees rounding noise in the neighbouring bins (ln of ~1e-13), so it gets 0.1 bin:
    the denominator is about 2 (ln N - ln 1e-13) ~ 76 and the numerator at most ~5, i.e. an offset below ~0.07 bin.
    """
    if m.family == "spec":
        return 0.02
    return 0.1 * bin_hz if m.id == "three-bin-logparabola" else 1e-6

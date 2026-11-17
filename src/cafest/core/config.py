"""Experiment configuration (YAML): everything an experiment may vary lives here, nothing is hard-coded in methods."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from os import PathLike
from pathlib import Path
from typing import Any

import yaml

from .grid import GridSpec
from .signals import BITS_PER_SYMBOL, SignalSpec


def _build(cls: type, data: dict | None, where: str) -> Any:
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    extra = set(data) - known
    if extra:
        raise ValueError(f"unknown keys in {where}: {sorted(extra)}")
    return cls(**data)


@dataclass
class SignalCfg:
    """Test-signal parameters (see SignalSpec); `noisy` selects which of the two signals gets noise."""

    modulation: str = "msk"
    fs: float = 600e3
    bitrate: float = 9600.0
    n: int = 10000
    f0: float = 30e3
    snr_db: float | None = 10.0
    noisy: str = "rx"  # "rx": clean reference (main series), "both": realistic series


@dataclass
class GridCfg:
    """Frequency grid in Hz: f_min and f_max included, step df."""

    f_min: float = 0.0
    f_max: float = 10000.0
    df: float = 1.0


@dataclass
class RefineCfg:
    """Refinement grid of capon-burg/music (and fine-search stages): step and half-window around the coarse estimate."""

    step_hz: float = 0.01
    halfwidth_hz: float = 50.0
    # half-window = max(halfwidth_hz, halfwidth_min_bins * coarse bin), coarse bin = fs/N_coarse
    halfwidth_min_bins: float = 1.0
    code_variant_points: int = 100  # control series "code variant": 100 points over +-halfwidth_hz (step ~1.01 Hz)


@dataclass
class UnknownDelayCfg:
    """Settings of the lag search (unknown delay): the lag window and the memory budget of the CAF."""

    lag_window: tuple = (-100, 100)  # integer lags [lo, hi] searched when estimate() gets `lags`
    mem_budget_mb: float = 256.0


@dataclass
class BackendCfg:
    """Backend settings: FFT worker count."""

    workers: int = 1


@dataclass
class MethodCfg:
    """One method of an experiment: registry name and its keyword parameters."""

    name: str = "fft-zeropad"
    params: dict = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Complete experiment configuration; load_config() reads it from YAML and validates it.

    The YAML keys are the fields of this class and of its section classes (SignalCfg, GridCfg, RefineCfg,
    UnknownDelayCfg, BackendCfg, MethodCfg); an unknown key raises ValueError.
    """

    reps: int = 100
    shift_range_hz: tuple = (0.0, 10000.0)
    signal: SignalCfg = field(default_factory=SignalCfg)
    grid: GridCfg = field(default_factory=GridCfg)
    refine: RefineCfg = field(default_factory=RefineCfg)
    unknown_delay: UnknownDelayCfg = field(default_factory=UnknownDelayCfg)
    backend: BackendCfg = field(default_factory=BackendCfg)
    methods: list = field(default_factory=lambda: [MethodCfg()])

    # ------------------------------------------------------------ derived objects
    def grid_spec(self) -> GridSpec:
        """Frequency grid of the experiment as a GridSpec (fs taken from the signal settings)."""
        return GridSpec(self.signal.fs, self.grid.f_min, self.grid.f_max, self.grid.df)

    def signal_spec(self, shift: float, delay: float = 0.0, phi: float = 0.0) -> SignalSpec:
        """SignalSpec for one realisation: the configured signal with the given shift (Hz), delay and phase."""
        s = self.signal
        return SignalSpec(
            modulation=s.modulation,
            fs=s.fs,
            bitrate=s.bitrate,
            n=s.n,
            f0=s.f0,
            delay=delay,
            shift=shift,
            phi=phi,
            snr_db=s.snr_db,
            noisy=s.noisy,
        )

    def refine_halfwidth_hz(self, coarse_bin_hz: float) -> float:
        """max(halfwidth_hz, halfwidth_min_bins * coarse bin): the window must cover the uncertainty of the coarse
        estimate."""
        return max(self.refine.halfwidth_hz, self.refine.halfwidth_min_bins * coarse_bin_hz)

    # ------------------------------------------------------------ (de)serialisation
    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        """Build and validate a config from a plain dict; unknown keys raise ValueError."""
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown top-level keys: {sorted(extra)}")
        cfg = cls(
            reps=int(d.get("reps", 100)),
            shift_range_hz=tuple(d.get("shift_range_hz", (0.0, 10000.0))),
            signal=_build(SignalCfg, d.get("signal"), "signal"),
            grid=_build(GridCfg, d.get("grid"), "grid"),
            refine=_build(RefineCfg, d.get("refine"), "refine"),
            unknown_delay=_build(UnknownDelayCfg, d.get("unknown_delay"), "unknown_delay"),
            backend=_build(BackendCfg, d.get("backend"), "backend"),
            methods=[_build(MethodCfg, m, "methods[]") for m in d.get("methods", [{"name": "fft-zeropad"}])],
        )
        cfg.unknown_delay.lag_window = tuple(int(x) for x in cfg.unknown_delay.lag_window)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ValueError when the settings are inconsistent."""
        if self.signal.modulation not in BITS_PER_SYMBOL:
            raise ValueError(f"unknown modulation {self.signal.modulation!r}")
        if self.signal.noisy not in ("rx", "both"):
            raise ValueError("signal.noisy must be 'rx' or 'both'")
        if self.refine.step_hz <= 0 or self.refine.halfwidth_hz <= 0:
            raise ValueError("refine.step_hz and refine.halfwidth_hz must be positive")
        lo, hi = self.unknown_delay.lag_window
        if lo > hi:
            raise ValueError("unknown_delay.lag_window must be [lo, hi] with lo <= hi")
        if self.reps < 1 or self.backend.workers < 1:
            raise ValueError("reps and backend.workers must be >= 1")
        _ = self.grid_spec().n_points  # raises if (f_max - f_min)/df is not an integer

    def to_dict(self) -> dict:
        """Plain dict (tuples as lists) that from_dict() reads back."""
        d = asdict(self)
        d["shift_range_hz"] = list(self.shift_range_hz)
        d["unknown_delay"]["lag_window"] = list(self.unknown_delay.lag_window)
        return d


def load_config(path: str | PathLike[str]) -> ExperimentConfig:
    """Read and validate a YAML experiment config."""
    return ExperimentConfig.from_dict(yaml.safe_load(Path(path).read_text()))


def dump_config(cfg: ExperimentConfig, path: str | PathLike[str]) -> None:
    """Write the config as YAML (key order kept)."""
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

"""Public API: Result, method registry with implementation, estimate()."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import backend
from .grid import GridSpec

LIBRARY, PACKAGE = "library", "package"


@dataclass
class Result:
    f_hat: float
    tau_hat: float | None
    diagnostics: dict = field(default_factory=dict)
    caf: np.ndarray | None = None  # CAF slice on the grid (kept only when keep_caf=True)


@dataclass(frozen=True)
class MethodInfo:
    name: str
    fn: Callable
    implementation: str   # library | package
    description: str


_REGISTRY: dict[str, MethodInfo] = {}


def register(name: str, implementation: str, description: str):
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError(f"method {name!r} registered twice")
        _REGISTRY[name] = MethodInfo(name, fn, implementation, description)
        return fn
    return deco


def methods() -> dict[str, MethodInfo]:
    return dict(_REGISTRY)


class Stages:
    """Wall-clock time per stage: pre (before FFT), fft (backend FFTs), mid (spectrum products), post (peak / refinement)."""

    def __init__(self) -> None:
        self.t = {"pre": 0.0, "fft": 0.0, "mid": 0.0, "post": 0.0}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] += time.perf_counter() - t0


def estimate(method: str, s1, s2, grid: GridSpec, *, mode: str = "A", keep_caf: bool = False, **params) -> Result:
    """Estimate the frequency shift of s2 relative to s1.

    mode "A": delay known, s1 is the template aligned with s2 (equal lengths); 1-D CAF slice.
    """
    if method not in _REGISTRY:
        raise KeyError(f"unknown method {method!r}; known: {sorted(_REGISTRY)}")
    if mode != "A":
        raise NotImplementedError("mode B is planned for a later stage")
    info = _REGISTRY[method]
    copied = any(not (isinstance(x, np.ndarray) and x.dtype == backend.DTYPE and x.flags.c_contiguous) for x in (s1, s2))
    s1 = backend.as_c128(s1)
    s2 = backend.as_c128(s2)
    if s1.shape != s2.shape or s1.ndim != 1:
        raise ValueError("mode A needs 1-D s1 and s2 of equal length")
    backend.reset_counters()
    stages = Stages()
    res = info.fn(s1, s2, grid, stages=stages, **params)
    res.diagnostics.update(
        implementation=info.implementation,
        stage_time=dict(stages.t),
        backend_counts=backend.counters.snapshot(),
        mode=mode,
        input_copied=copied,   # True: input was converted/copied to complex128 C-contiguous
    )
    if not keep_caf:
        res.caf = None
    return res

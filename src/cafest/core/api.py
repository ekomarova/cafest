"""Public API: Result, method registry with implementation, estimate()."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import backend
from .grid import GridSpec

LIBRARY, PACKAGE = "library", "package"


@dataclass
class Result:
    """Outcome of one estimate() call.

    `diagnostics` is service information about the run (timings and call counts, used to compare methods).
    Always present: implementation ("library" for a plain library call, "package" for an algorithm written in this
    package), mode ("A" or "B"), input_copied, stage_time (seconds for "pre", "fft", "mid", "post") and
    backend_counts (fft_calls, fft_lengths as (n, batch, "fwd" or "inv"), czt_calls, oaconv_calls, svd_calls,
    eigh_calls, solve_calls, matmul_calls). Mode B adds lags, n_lags and caf_bytes; two-stage methods add two_stage,
    coarse_f_hat and coarse_tau; methods add their own keys (for example nfft, n_blocks, order, d).
    """

    f_hat: float
    tau_hat: float | None
    diagnostics: dict = field(default_factory=dict)
    caf: np.ndarray | None = None  # CAF slice on the grid (kept only when keep_caf=True)


@dataclass(frozen=True)
class MethodInfo:
    """One registry entry: the method function and how it is run (modes, two-stage refinement)."""

    name: str
    fn: Callable
    implementation: str  # library | package
    description: str
    modes: tuple = ("A",)  # "B": fn accepts lags=(lo, hi) and works on a window of lags itself
    # True: mode B = coarse fft-unpadded over all lags, then this method at the found lag (two-stage)
    refine: bool = False


_REGISTRY: dict[str, MethodInfo] = {}


def register(
    name: str, implementation: str, description: str, modes: tuple = ("A",), refine: bool = False
) -> Callable[[Callable], Callable]:
    """Decorator that adds a method function to the registry under `name`; a repeated name raises ValueError."""

    def deco(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"method {name!r} registered twice")
        _REGISTRY[name] = MethodInfo(name, fn, implementation, description, tuple(modes), refine)
        return fn

    return deco


def methods() -> dict[str, MethodInfo]:
    """Copy of the registry: method name -> MethodInfo."""
    return dict(_REGISTRY)


class Stages:
    """Wall-clock time per stage: pre (before FFT), fft (backend FFTs), mid (spectrum products), post (peak /
    refinement)."""

    def __init__(self) -> None:
        self.t = {"pre": 0.0, "fft": 0.0, "mid": 0.0, "post": 0.0}

    @contextmanager
    def __call__(self, name: str) -> Generator[None]:
        """Context manager that adds the elapsed time of its body to stage `name`."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] += time.perf_counter() - t0


def _segment(rx: np.ndarray, lag: int, m: int) -> np.ndarray:
    """rx[lag : lag + m] with zero extension (the A(lag, .) alignment window)."""
    seg = np.zeros(m, dtype=backend.DTYPE)
    lo, hi = max(lag, 0), min(lag + m, rx.shape[0])
    if hi > lo:
        seg[lo - lag : hi - lag] = rx[lo:hi]
    return seg


def estimate(
    method: str,
    s1: ArrayLike,
    s2: ArrayLike,
    grid: GridSpec,
    *,
    mode: str = "A",
    lags: tuple | None = None,
    keep_caf: bool = False,
    **params: Any,
) -> Result:
    """Estimate the frequency shift of s2 relative to s1.

    mode "A": delay known, s1 is the template aligned with s2 (equal lengths); 1-D CAF slice.
    mode "B": delay unknown; `lags=(lo, hi)` is the window of integer lags (rx[k + lag] aligned with ref[k]); the CAF is
              (n_lags, F) and the result carries tau_hat (the lag of the maximum). s2 may be longer than s1.
    """
    if method not in _REGISTRY:
        raise KeyError(f"unknown method {method!r}; known: {sorted(_REGISTRY)}")
    if mode not in ("A", "B"):
        raise ValueError("mode must be 'A' or 'B'")
    info = _REGISTRY[method]
    copied = any(
        not (isinstance(x, np.ndarray) and x.dtype == backend.DTYPE and x.flags.c_contiguous) for x in (s1, s2)
    )
    s1 = backend.as_c128(s1)
    s2 = backend.as_c128(s2)
    if s1.ndim != 1 or s2.ndim != 1:
        raise ValueError("s1 and s2 must be 1-D")
    backend.reset_counters()
    stages = Stages()
    if mode == "A":
        if s1.shape != s2.shape:
            raise ValueError("mode A needs s1 and s2 of equal length")
        res = info.fn(s1, s2, grid, stages=stages, **params)
    else:
        if lags is None:
            raise ValueError("mode B needs an explicit lag window lags=(lo, hi) (set it in the experiment config)")
        m, nx = s1.shape[0], s2.shape[0]
        lo, hi = int(lags[0]), int(lags[1])
        if not (-(m - 1) <= lo <= hi <= nx - 1):
            raise ValueError(f"lags {(lo, hi)} outside [{-(m - 1)}, {nx - 1}]")
        if "B" in info.modes:
            res = info.fn(s1, s2, grid, stages=stages, lags=(lo, hi), **params)
        elif info.refine:
            coarse_params = {"k": params["k"]} if "k" in params else {}
            coarse = _REGISTRY["fft-unpadded"].fn(s1, s2, grid, stages=stages, lags=(lo, hi), **coarse_params)
            tau = int(coarse.tau_hat)
            res = info.fn(s1, _segment(s2, tau, m), grid, stages=stages, **params)
            res.tau_hat = float(tau)
            res.diagnostics.update(coarse_f_hat=coarse.f_hat, coarse_tau=tau, two_stage=True)
            res.caf = coarse.caf
        else:
            raise NotImplementedError(f"method {method!r} has no mode B")
        n_lags = hi - lo + 1
        res.diagnostics.update(
            lags=(lo, hi), n_lags=n_lags, caf_bytes=int(res.caf.nbytes) if res.caf is not None else 0
        )
    res.diagnostics.update(
        implementation=info.implementation,
        stage_time=dict(stages.t),
        backend_counts=backend.counters.snapshot(),
        mode=mode,
        input_copied=copied,  # True: input was converted/copied to complex128 C-contiguous
    )
    if not keep_caf:
        res.caf = None
    return res

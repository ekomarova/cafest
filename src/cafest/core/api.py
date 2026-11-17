"""Public API: the method registry and estimate(), the single entry point for all methods."""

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
KNOWN_DELAY, UNKNOWN_DELAY = "known_delay", "unknown_delay"


@dataclass
class Result:
    """Outcome of one estimate() call.

    f_hat: estimated frequency shift of rx relative to ref, Hz (positive when rx is shifted up).
    tau_hat: lag in samples of the CAF maximum (unknown_delay mode only, otherwise None).
    caf: CAF on the grid, kept only with keep_caf=True; known_delay: shape (n_freqs,), unknown_delay: (n_lags, n_freqs).
    diagnostics: run information used to compare methods. Always present:
      implementation: "library" (plain library call) or "package" (algorithm written in this package);
      mode: "known_delay" or "unknown_delay";
      input_copied: True if the inputs had to be converted to C-contiguous complex128;
      stage_time: seconds spent in "pre", "fft", "mid" and "post";
      backend_counts: number of backend calls (fft_calls, fft_lengths, czt_calls, oaconv_calls, svd_calls, eigh_calls,
        solve_calls, matmul_calls); fft_lengths holds (length, batch, "fwd" or "inv").
    The unknown_delay mode adds lags, n_lags and caf_bytes. Two-stage methods add two_stage, coarse_f_hat and
    coarse_tau. Each method may add its own keys.
    """

    f_hat: float
    tau_hat: float | None
    diagnostics: dict = field(default_factory=dict)
    caf: np.ndarray | None = None


@dataclass(frozen=True)
class MethodInfo:
    """Registry entry: the method function and how estimate() runs it."""

    name: str
    fn: Callable
    implementation: str  # LIBRARY or PACKAGE
    description: str
    modes: tuple = (KNOWN_DELAY,)  # UNKNOWN_DELAY: fn accepts lags=(lo, hi) and searches the lag window itself
    # True: in unknown_delay mode a coarse fft-unpadded search finds the lag, then this method runs at that lag
    refine: bool = False


_REGISTRY: dict[str, MethodInfo] = {}


def register(
    name: str, implementation: str, description: str, modes: tuple = (KNOWN_DELAY,), refine: bool = False
) -> Callable[[Callable], Callable]:
    """Decorator that registers a method function under `name`; a repeated name raises ValueError."""

    def decorator(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"method {name!r} registered twice")
        _REGISTRY[name] = MethodInfo(name, fn, implementation, description, tuple(modes), refine)
        return fn

    return decorator


def methods() -> dict[str, MethodInfo]:
    """Copy of the registry: method name -> MethodInfo."""
    return dict(_REGISTRY)


class Stages:
    """Wall-clock time per stage, in seconds.

    pre: before the FFT; fft: backend FFTs; mid: spectrum products; post: peak search and refinement.
    """

    def __init__(self) -> None:
        self.t = {"pre": 0.0, "fft": 0.0, "mid": 0.0, "post": 0.0}

    @contextmanager
    def __call__(self, name: str) -> Generator[None]:
        """Context manager that adds the time spent in its body to stage `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] += time.perf_counter() - start


def _aligned_window(rx: np.ndarray, lag: int, length: int) -> np.ndarray:
    """rx[lag : lag + length], zero-filled where the window leaves rx."""
    window = np.zeros(length, dtype=backend.DTYPE)
    lo, hi = max(lag, 0), min(lag + length, rx.shape[0])
    if hi > lo:
        window[lo - lag : hi - lag] = rx[lo:hi]
    return window


def estimate(
    method: str,
    ref: ArrayLike,
    rx: ArrayLike,
    grid: GridSpec,
    *,
    mode: str = KNOWN_DELAY,
    lags: tuple | None = None,
    keep_caf: bool = False,
    **params: Any,
) -> Result:
    """Estimate the frequency shift of the received signal `rx` relative to the reference `ref`.

    Convention: CAF(lag, f) = sum_k rx[k + lag] * conj(ref[k]) * exp(-2j*pi*f*k/fs), so a positive shift gives a
    positive f_hat. The frequency grid is `grid`, ends included, in Hz.

    mode "known_delay": the delay is known; `ref` and `rx` have equal length and are already aligned.
    mode "unknown_delay": the delay is unknown; `lags=(lo, hi)` is the window of integer lags to search, with rx
    zero-extended outside its length, and `rx` may be longer than `ref`. The result carries tau_hat, the lag of the
    maximum.

    Raises KeyError for an unknown method and ValueError for invalid signals, mode or lags.
    """
    if method not in _REGISTRY:
        raise KeyError(f"unknown method {method!r}; known: {sorted(_REGISTRY)}")
    if mode not in (KNOWN_DELAY, UNKNOWN_DELAY):
        raise ValueError(f"mode must be {KNOWN_DELAY!r} or {UNKNOWN_DELAY!r}, got {mode!r}")
    info = _REGISTRY[method]
    input_copied = any(
        not (isinstance(x, np.ndarray) and x.dtype == backend.DTYPE and x.flags.c_contiguous) for x in (ref, rx)
    )
    ref = backend.as_c128(ref)
    rx = backend.as_c128(rx)
    if ref.ndim != 1 or rx.ndim != 1:
        raise ValueError(f"ref and rx must be 1-D, got shapes {ref.shape} and {rx.shape}")
    backend.reset_counters()
    stages = Stages()
    if mode == KNOWN_DELAY:
        if ref.shape != rx.shape:
            raise ValueError(
                f"mode {KNOWN_DELAY!r} needs ref and rx of equal length, got {ref.shape[0]} and {rx.shape[0]}"
            )
        result = info.fn(ref, rx, grid, stages=stages, **params)
    else:
        if lags is None:
            raise ValueError(
                f"mode {UNKNOWN_DELAY!r} needs an explicit lag window lags=(lo, hi) (set it in the experiment config)"
            )
        n_ref, n_rx = ref.shape[0], rx.shape[0]
        lag_lo, lag_hi = int(lags[0]), int(lags[1])
        if not (-(n_ref - 1) <= lag_lo <= lag_hi <= n_rx - 1):
            raise ValueError(f"lags {(lag_lo, lag_hi)} outside [{-(n_ref - 1)}, {n_rx - 1}]")
        if UNKNOWN_DELAY in info.modes:
            result = info.fn(ref, rx, grid, stages=stages, lags=(lag_lo, lag_hi), **params)
        elif info.refine:
            coarse_params = {"k": params["k"]} if "k" in params else {}
            coarse = _REGISTRY["fft-unpadded"].fn(ref, rx, grid, stages=stages, lags=(lag_lo, lag_hi), **coarse_params)
            coarse_lag = int(coarse.tau_hat)
            result = info.fn(ref, _aligned_window(rx, coarse_lag, n_ref), grid, stages=stages, **params)
            result.tau_hat = float(coarse_lag)
            result.diagnostics.update(coarse_f_hat=coarse.f_hat, coarse_tau=coarse_lag, two_stage=True)
            result.caf = coarse.caf
        else:
            raise NotImplementedError(f"method {method!r} has no mode {UNKNOWN_DELAY!r}")
        result.diagnostics.update(
            lags=(lag_lo, lag_hi),
            n_lags=lag_hi - lag_lo + 1,
            caf_bytes=int(result.caf.nbytes) if result.caf is not None else 0,
        )
    result.diagnostics.update(
        implementation=info.implementation,
        stage_time=dict(stages.t),
        backend_counts=backend.counters.snapshot(),
        mode=mode,
        input_copied=input_copied,
    )
    if not keep_caf:
        result.caf = None
    return result

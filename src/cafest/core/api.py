"""Public API: the method registry and estimate(), the single entry point for all methods."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .grid import GridSpec
from .lags import check_lags


@dataclass
class Result:
    """Outcome of one estimate() call.

    f_hat: frequency shift of rx relative to ref, Hz (positive when rx is shifted up).
    tau_hat: lag of the CAF maximum in samples; None without `lags`.
    caf: CAF on the grid, kept only with keep_caf=True; shape (n_freqs,), or (n_lags, n_freqs) with `lags`.
    diagnostics: run information for comparing methods: input_copied (the inputs were converted to complex128),
      stage_time (seconds in pre, fft, mid, post). With `lags` also lags, n_lags and caf_bytes; two-stage methods add
      two_stage, coarse_f_hat and coarse_tau; a method may add its own keys.
    """

    f_hat: float
    tau_hat: int | None
    diagnostics: dict = field(default_factory=dict)
    caf: np.ndarray | None = None


@dataclass(frozen=True)
class MethodInfo:
    """Registry entry: the method function and how estimate() runs it."""

    name: str
    fn: Callable
    description: str
    lag_search: bool = False  # True: fn accepts lags=(lo, hi) and searches the lag window itself
    # True: with lags, a coarse fft-unpadded search finds the lag, then this method runs at that lag
    refine: bool = False


_REGISTRY: dict[str, MethodInfo] = {}


def register(
    name: str, description: str, lag_search: bool = False, refine: bool = False
) -> Callable[[Callable], Callable]:
    """Decorator that registers a method function under `name`; a repeated name raises ValueError."""

    def decorator(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"method {name!r} registered twice")
        _REGISTRY[name] = MethodInfo(name, fn, description, lag_search, refine)
        return fn

    return decorator


def methods() -> dict[str, MethodInfo]:
    """Copy of the registry: method name -> MethodInfo."""
    return dict(_REGISTRY)


class Stages:
    """Wall-clock time per stage, in seconds.

    pre: before the FFT; fft: the FFTs; mid: spectrum products; post: peak search and refinement.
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


def stage(stages: Stages | None, name: str) -> AbstractContextManager[Any]:
    """Timer context of stage `name`, or a no-op when no timer is given."""
    return stages(name) if stages is not None else nullcontext()


def _aligned_window(rx: np.ndarray, lag: int, length: int) -> np.ndarray:
    """rx[lag : lag + length], zero-filled where the window leaves rx."""
    window = np.zeros(length, dtype=np.complex128)
    lo, hi = max(lag, 0), min(lag + length, rx.shape[0])
    if hi > lo:
        window[lo - lag : hi - lag] = rx[lo:hi]
    return window


def _check_finite(name: str, x: np.ndarray) -> None:
    """Raise ValueError if the 1-D complex array `x` has NaN or inf; the message gives the count and first index."""
    # NaN and inf propagate through a sum, so a finite sum proves every element is finite: one pass, no temporary
    # array (about 3% of one FFT). A sum that overflows although every element is finite falls through to the exact
    # check below and is accepted.
    with np.errstate(over="ignore", invalid="ignore"):
        if np.isfinite(x.sum()):
            return
    bad = ~np.isfinite(x)
    if bad.any():
        first = int(np.argmax(bad))
        raise ValueError(
            f"{name} contains {int(bad.sum())} non-finite value(s) (NaN or inf), first at index {first}: {x[first]}"
        )


# Only the speed of _check_nonzero depends on this: a signal is searched from its start in pieces of this many samples.
_ZERO_CHECK_HEAD = 1024


def _check_nonzero(name: str, x: np.ndarray) -> None:
    """Raise ValueError if the non-empty 1-D complex array `x` is all zeros (an empty array is left to the methods)."""
    # any() does not stop at the first non-zero element of a complex array; a real signal has a non-zero sample in its
    # first few, so look there first and scan the rest only if the start is all zeros. The answer is exact either way.
    if x.size == 0 or x[:_ZERO_CHECK_HEAD].any() or x.any():
        return
    raise ValueError(
        f"{name} is all zeros: the CAF is identically zero and has no peak, so there is no shift to estimate"
    )


def _prepare_signals(ref: ArrayLike, rx: ArrayLike) -> tuple[np.ndarray, np.ndarray, bool]:
    """1-D finite non-zero complex128 C-contiguous versions of the inputs, and whether any had to be converted."""
    copied = any(
        not (isinstance(x, np.ndarray) and x.dtype == np.complex128 and x.flags.c_contiguous) for x in (ref, rx)
    )
    ref, rx = np.asarray(ref, dtype=np.complex128), np.asarray(rx, dtype=np.complex128)
    # Check before np.ascontiguousarray: it turns a 0-d scalar into a 1-element array and would hide the error.
    if ref.ndim != 1 or rx.ndim != 1:
        raise ValueError(f"ref and rx must be 1-D, got shapes {ref.shape} and {rx.shape}")
    # A NaN would give a plausible-looking f_hat (0.0 in some methods) instead of an error, so it is rejected here.
    _check_finite("ref", ref)
    _check_finite("rx", rx)
    # With either signal zero the CAF is zero everywhere and argmax returns the first grid point: a number that looks
    # like an estimate but depends only on the grid, and differs between methods.
    _check_nonzero("ref", ref)
    _check_nonzero("rx", rx)
    return np.ascontiguousarray(ref), np.ascontiguousarray(rx), copied


def _search_lags(
    info: MethodInfo,
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    stages: Stages,
    lags: tuple[int, int],
    params: dict[str, Any],
) -> Result:
    """Run a method over the lag window: directly if it searches lags itself, otherwise in two stages."""
    if info.lag_search:
        return info.fn(ref, rx, grid, stages=stages, lags=lags, **params)
    if not info.refine:
        raise NotImplementedError(f"method {info.name!r} does not support lags")
    # The coarse search uses the same block-sum length k as the refiner's own coarse step.
    coarse_params = {"k": params["k"]} if "k" in params else {}
    coarse = _REGISTRY["fft-unpadded"].fn(ref, rx, grid, stages=stages, lags=lags, **coarse_params)
    coarse_lag = coarse.tau_hat
    result = info.fn(ref, _aligned_window(rx, coarse_lag, ref.shape[0]), grid, stages=stages, **params)
    result.tau_hat = coarse_lag
    result.diagnostics.update(coarse_f_hat=coarse.f_hat, coarse_tau=coarse_lag, two_stage=True)
    result.caf = coarse.caf
    return result


def estimate(
    method: str,
    ref: ArrayLike,
    rx: ArrayLike,
    grid: GridSpec,
    *,
    lags: tuple[int, int] | None = None,
    keep_caf: bool = False,
    **params: Any,
) -> Result:
    """Estimate the frequency shift of `rx` relative to `ref`.

    CAF(lag, f) = sum_k rx[k + lag] * conj(ref[k]) * exp(-2j*pi*f*k/fs), so a positive shift gives a positive f_hat.
    `grid` (a `GridSpec`) holds the frequencies to search, in Hz, ends included, and the sampling rate `grid.fs` of
    `ref` and `rx`. There is no separate sampling-rate argument: if `grid.fs` differs from the real rate of the
    signals, the result is in wrong Hz and no error is raised.

    Without `lags` the delay is known: `ref` and `rx` have equal length and are aligned. With `lags=(lo, hi)` the
    integer lags in that window are searched (rx is zero-extended and may be longer than `ref`) and the result has
    tau_hat.

    Raises KeyError for an unknown method and ValueError for invalid signals (not 1-D, containing NaN or inf, or
    all zeros) or lags.
    """
    if method not in _REGISTRY:
        raise KeyError(f"unknown method {method!r}; known: {sorted(_REGISTRY)}")
    info = _REGISTRY[method]
    ref, rx, input_copied = _prepare_signals(ref, rx)
    stages = Stages()
    if lags is None:
        if ref.shape != rx.shape:
            raise ValueError(f"without lags ref and rx must have equal length, got {ref.shape[0]} and {rx.shape[0]}")
        result = info.fn(ref, rx, grid, stages=stages, **params)
    else:
        lags = check_lags(lags, ref.shape[0], rx.shape[0])
        result = _search_lags(info, ref, rx, grid, stages, lags, params)
        result.diagnostics.update(
            lags=lags,
            n_lags=lags[1] - lags[0] + 1,
            caf_bytes=int(result.caf.nbytes) if result.caf is not None else 0,
        )
    result.diagnostics.update(stage_time=dict(stages.t), input_copied=input_copied)
    if not keep_caf:
        result.caf = None
    return result

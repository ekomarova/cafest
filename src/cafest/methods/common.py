"""Pieces shared by the filter-bank methods filterbank-overlap-save and filterbank-scipy.

The small functions out_index / valid_slice / conj_ref are separate on purpose: the mutation tests
patch them and the comparison tests must fail.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import numpy as np

from ..core import backend
from ..core.api import Stages


def conj_ref(ref: np.ndarray) -> np.ndarray:
    """The reference enters the kernel conjugated: A(f) = sum_k rx[k] conj(ref[k]) exp(-2 pi j f k / fs),
    so a received signal shifted up by f0 gives a peak at +f0."""
    return np.conj(ref)


def out_index(lag: int, m: int) -> int:
    """Index of A(lag, .) in the full linear convolution of rx with the reversed kernel."""
    return lag + m - 1


def valid_slice(nfft: int, m: int) -> slice:
    """Standard overlap-save: the first m-1 outputs of the circular convolution are wrapped, the rest are valid."""
    return slice(m - 1, nfft)


def bank(
    ref: np.ndarray, freqs: np.ndarray, fs: float, nfft: int | None = None, out: np.ndarray | None = None
) -> np.ndarray:
    """Filter bank h_f[j] = conj(ref)[M-1-j] * exp(-2 pi j f (M-1-j) / fs), shape (F, nfft or M), zero padded.

    The phase f * k is reduced modulo fs before the exponential, so large f * k does not lose precision.
    `out` is an optional preallocated (>= F rows, width) complex128 workspace; rows [:F] are filled and returned.
    Raises ValueError when `out` does not fit.
    """
    m = ref.shape[0]
    width = m if nfft is None else nfft
    nf = freqs.shape[0]
    if width < m:
        raise ValueError(f"width {width} is smaller than the reference length {m}")
    if out is None:
        out = np.empty((nf, width), dtype=backend.DTYPE)
    if out.dtype != backend.DTYPE or out.ndim != 2 or out.shape[0] < nf or out.shape[1] != width:
        raise ValueError(
            f"out must be complex128 with shape (>= {nf}, {width}), got {out.dtype} with shape {out.shape}"
        )
    view = out[:nf]
    k = np.arange(m, dtype=np.float64)
    ph = np.fmod(np.outer(freqs, k), fs)
    g = conj_ref(ref)[None, :] * np.exp(-2j * np.pi * ph / fs)
    view[:, :m] = g[:, ::-1]
    view[:, m:] = 0
    return view


def filters_per_chunk(nfft: int, budget_mb: float, copies: int = 3) -> int:
    """How many filters fit in the memory budget (H, HF, Y: `copies` complex128 arrays of nfft per filter)."""
    return max(1, int(budget_mb * 1024 * 1024 // (copies * 16 * nfft)))


def check_lags(lags: tuple[int, int], m: int, nx: int) -> tuple[int, int]:
    """Lag window (lo, hi) as ints; raises ValueError when it leaves [-(m - 1), nx - 1]."""
    lo, hi = int(lags[0]), int(lags[1])
    if not (-(m - 1) <= lo <= hi <= nx - 1):
        raise ValueError(f"lags {lags} outside [{-(m - 1)}, {nx - 1}]")
    return lo, hi


class _Null:
    def __enter__(self) -> _Null:
        return self

    def __exit__(self, *a: object) -> bool:
        return False


def stage(stages: Stages | None, name: str) -> AbstractContextManager[Any]:
    """Stage timer context, or a no-op when no timer is given."""
    return stages(name) if stages is not None else _Null()


def lag_products(ref: np.ndarray, rx: np.ndarray, lags: tuple[int, int]) -> np.ndarray:
    """P[t, k] = rx[k + lag_t] * conj(ref[k]) for lag_t = lags[0] + t, rx zero-extended outside [0, Nx). Shape (n_lags,
    M)."""
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = check_lags(lags, m, nx)
    left = max(0, -lo)  # zeros needed before rx[0]
    right = max(0, hi + m - nx)  # zeros needed after rx[Nx-1]
    xp = np.concatenate([np.zeros(left, backend.DTYPE), rx, np.zeros(right, backend.DTYPE)])
    win = np.lib.stride_tricks.sliding_window_view(xp, m)  # win[j] = xp[j : j + m]
    return win[lo + left : hi + left + 1] * conj_ref(ref)[None, :]


def lags_per_chunk(width: int, budget_mb: float, copies: int = 3) -> int:
    """How many lags fit in the memory budget when each lag needs `copies` complex128 rows of `width` elements."""
    return max(1, int(budget_mb * 1024 * 1024 // (copies * 16 * max(width, 1))))

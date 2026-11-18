"""Lag-window helpers shared by estimate() and the lag-searching methods: window check, lag products, chunking."""

from __future__ import annotations

import operator

import numpy as np


def check_lags(lags: tuple[int, int], n_ref: int, n_rx: int) -> tuple[int, int]:
    """The lag window (lo, hi); ValueError unless both are integers with -(n_ref - 1) <= lo <= hi <= n_rx - 1."""
    try:
        lo, hi = (operator.index(x) for x in lags)
    except (TypeError, ValueError) as err:
        raise ValueError(f"lags must be a pair of integers (lo, hi), got {lags!r}") from err
    if not (-(n_ref - 1) <= lo <= hi <= n_rx - 1):
        raise ValueError(f"lags {(lo, hi)} outside [{-(n_ref - 1)}, {n_rx - 1}]")
    return lo, hi


def conj_ref(ref: np.ndarray) -> np.ndarray:
    """The reference enters the CAF conjugated: A(f) = sum_k rx[k] conj(ref[k]) exp(-2 pi j f k / fs),
    so a received signal shifted up by f0 gives a peak at +f0."""
    return np.conj(ref)


def lag_products(ref: np.ndarray, rx: np.ndarray, lags: tuple[int, int]) -> np.ndarray:
    """P[t, k] = rx[k + lag_t] * conj(ref[k]) for lag_t = lags[0] + t, rx zero-extended outside [0, Nx). Shape (n_lags,
    M)."""
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = check_lags(lags, m, nx)
    left = max(0, -lo)  # zeros needed before rx[0]
    right = max(0, hi + m - nx)  # zeros needed after rx[Nx-1]
    xp = np.concatenate([np.zeros(left, np.complex128), rx, np.zeros(right, np.complex128)])
    win = np.lib.stride_tricks.sliding_window_view(xp, m)  # win[j] = xp[j : j + m]
    return win[lo + left : hi + left + 1] * conj_ref(ref)[None, :]


def lags_per_chunk(width: int, budget_mb: float, copies: int = 3) -> int:
    """How many lags fit in the memory budget when each lag needs `copies` complex128 rows of `width` elements."""
    return max(1, int(budget_mb * 1024 * 1024 // (copies * 16 * max(width, 1))))

"""Filter bank of the filterbank-overlap-save and filterbank-scipy methods.

The small functions out_index / valid_slice are separate on purpose: the mutation tests patch them and the comparison
tests must fail.
"""

from __future__ import annotations

import numpy as np

from ..core.lags import conj_ref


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
        out = np.empty((nf, width), dtype=np.complex128)
    if out.dtype != np.complex128 or out.ndim != 2 or out.shape[0] < nf or out.shape[1] != width:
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

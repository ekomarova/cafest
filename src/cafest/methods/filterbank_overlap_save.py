"""filterbank-overlap-save: CAF through a filter bank and sectioned (overlap-save) convolution.

Section length is nfft = next_fast_len(L + M - 1) with L = c*M (c is a parameter, its default was chosen by timing on
a dev set); the block advance is nfft - M + 1. The first M-1 outputs of each circular convolution are wrapped around and
discarded (standard overlap-save).
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import numpy as np
import scipy.fft

from .. import filter_bank
from ..core.api import Result, Stages, register, stage
from ..core.grid import GridSpec
from ..core.lags import check_lags
from ..core.peak import argmax_abs, argmax_abs_2d


def caf_filterbank_overlap_save(
    ref: np.ndarray,
    rx: np.ndarray,
    freqs: np.ndarray,
    fs: float,
    lags: tuple[int, int] = (0, 0),
    c: int = 2,
    mem_budget_mb: float = 256.0,
    stages: Stages | None = None,
    nfft: int | None = None,
) -> tuple[np.ndarray, dict]:
    """A(lag, f) for lag in [lags[0], lags[1]] and every f in freqs: array (n_lags, F), plus a plan dict.

    Section FFT length: nfft if given, else fast_len(c*M + M - 1).
    """
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = check_lags(lags, m, nx)
    if nfft is None:
        nfft = scipy.fft.next_fast_len(int(c * m) + m - 1, real=False)
    elif nfft < m:
        raise ValueError(f"nfft must be >= len(ref), got nfft={nfft}, len(ref)={m}")
    step = nfft - m + 1
    o0, o1 = filter_bank.out_index(lo, m), filter_bank.out_index(hi, m)
    blocks = range(o0 // step, o1 // step + 1)
    nf = freqs.shape[0]
    out = np.empty((hi - lo + 1, nf), dtype=np.complex128)
    fc = min(filter_bank.filters_per_chunk(nfft, mem_budget_mb), nf)
    workspace = np.empty((fc, nfft), dtype=np.complex128)  # reused for every chunk

    def tick(name: str) -> AbstractContextManager[Any]:
        return stage(stages, name)

    with tick("pre"):
        xp = np.zeros((blocks.stop) * step + nfft, dtype=np.complex128)
        # A lag window that ends before the end of rx needs only the first sections: copy what the buffer can hold
        # (no section reads beyond it).
        used = min(nx, xp.shape[0] - (m - 1))
        xp[m - 1 : m - 1 + used] = rx[:used]
        sections = np.stack([xp[b * step : b * step + nfft] for b in blocks])
    with tick("fft"):
        xf = scipy.fft.fft(sections, axis=1)
    vs = filter_bank.valid_slice(nfft, m)
    for c0 in range(0, nf, fc):
        fch = freqs[c0 : c0 + fc]
        with tick("pre"):
            h = filter_bank.bank(ref, fch, fs, nfft, out=workspace)
        with tick("fft"):
            hf = scipy.fft.fft(h, axis=1)
        for bi, b in enumerate(blocks):
            with tick("mid"):
                y = hf * xf[bi][None, :]
            with tick("fft"):
                z = scipy.fft.ifft(y, axis=1)
            with tick("post"):
                valid = z[:, vs]  # outputs b*step + (0 .. step-1)
                g0 = b * step
                a, e = max(o0, g0), min(o1, g0 + step - 1)
                out[a - o0 : e - o0 + 1, c0 : c0 + fc] = valid[:, a - g0 : e - g0 + 1].T
    return out, {"nfft": nfft, "step": step, "n_blocks": len(blocks), "filters_per_chunk": fc, "c": c}


@register(
    "filterbank-overlap-save",
    "filter bank + overlap-save convolution; without lags: lag 0 only (accuracy only)",
    lag_search=True,
)
def filterbank_overlap_save(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    c: int = 2,
    mem_budget_mb: float = 256.0,
    nfft: int | None = None,
    lags: tuple[int, int] | None = None,
) -> Result:
    """Peak of the filter-bank CAF computed by overlap-save convolution.

    Run through ``cafest.estimate("filterbank-overlap-save", ref, rx, grid, ...)``. Without `lags` only lag 0 is
    computed (an accuracy reference, not a fast path).

    Parameters
    ----------
    c : int, optional
        Section length factor: each section takes about c * len(ref) new samples of `rx`. It only affects speed, not
        the CAF. A small c wastes work: the first len(ref) - 1 outputs of every section are discarded and there are
        many sections. A large c makes each FFT longer and fits fewer filters into `mem_budget_mb` per pass; on a
        dev set c = 8 was 3-4 times slower than c = 2, and c = 1 and c = 2 were about equally fast. Default: 2.
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. The frequencies are processed in chunks that fit into it, so
        a smaller value lowers peak memory at the cost of speed. It does not change the CAF. Default: 256.0.
    nfft : int, optional
        Section FFT length, at least len(ref); overrides `c`. Default: None (next fast length of
        (c + 1) * len(ref) - 1).
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.

    Returns
    -------
    Result
        `caf`: the CAF on the grid. diagnostics: nfft, step, n_blocks, filters_per_chunk, c.

    Raises
    ------
    ValueError
        If nfft < len(ref).

    Examples
    --------
    >>> cafest.estimate("filterbank-overlap-save", ref, rx, grid, c=2).f_hat
    """
    freqs = grid.freqs()
    if lags is not None:
        caf2d, plan = caf_filterbank_overlap_save(
            ref, rx, freqs, grid.fs, lags, c=c, mem_budget_mb=mem_budget_mb, stages=stages, nfft=nfft
        )
        with stages("post"):
            i, j = argmax_abs_2d(caf2d)
        return Result(float(freqs[j]), lags[0] + i, plan, caf2d)
    caf2d, plan = caf_filterbank_overlap_save(
        ref, rx, freqs, grid.fs, (0, 0), c=c, mem_budget_mb=mem_budget_mb, stages=stages, nfft=nfft
    )
    with stages("post"):
        caf = caf2d[0]
        k = argmax_abs(caf)
    return Result(float(freqs[k]), None, plan, caf)

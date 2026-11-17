"""filterbank-overlap-save: CAF through a filter bank and sectioned (overlap-save) convolution.

Logic is own (bank, sections, spectrum products); every FFT goes through the backend. Section length is
nfft = fast_len(L + M - 1) with L = c*M (c is a parameter, scanned on a dev set); the block advance is nfft - M + 1.
The first M-1 outputs of each circular convolution are wrapped around and discarded (standard overlap-save).
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import numpy as np

from ..core import backend
from ..core.api import KNOWN_DELAY, PACKAGE, UNKNOWN_DELAY, Result, Stages, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs, argmax_abs_2d
from . import common


def caf_filterbank_os(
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

    Section FFT length: nfft if given (e.g. the GPU-code variant 8*step2(M)), else fast_len(c*M + M - 1).
    """
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = common.check_lags(lags, m, nx)
    if nfft is None:
        nfft = backend.fast_len(int(c * m) + m - 1)
    elif nfft < m:
        raise ValueError("nfft must be >= len(ref)")
    step = nfft - m + 1
    o0, o1 = common.out_index(lo, m), common.out_index(hi, m)
    blocks = range(o0 // step, o1 // step + 1)
    nf = freqs.shape[0]
    out = np.empty((hi - lo + 1, nf), dtype=backend.DTYPE)
    fc = min(common.filters_per_chunk(nfft, mem_budget_mb), nf)
    workspace = np.empty((fc, nfft), dtype=backend.DTYPE)  # reused for every chunk

    def tick(name: str) -> AbstractContextManager[Any]:
        return common.stage(stages, name)

    with tick("pre"):
        xp = np.zeros((blocks.stop) * step + nfft, dtype=backend.DTYPE)
        xp[m - 1 : m - 1 + nx] = rx
        sections = np.stack([xp[b * step : b * step + nfft] for b in blocks])
    with tick("fft"):
        xf = backend.fft(sections, axis=1)
    vs = common.valid_slice(nfft, m)
    for c0 in range(0, nf, fc):
        fch = freqs[c0 : c0 + fc]
        with tick("pre"):
            h = common.bank(ref, fch, fs, nfft, out=workspace)
        with tick("fft"):
            hf = backend.fft(h, axis=1)
        for bi, b in enumerate(blocks):
            with tick("mid"):
                y = hf * xf[bi][None, :]
            with tick("fft"):
                z = backend.ifft(y, axis=1)
            with tick("post"):
                valid = z[:, vs]  # outputs b*step + (0 .. step-1)
                g0 = b * step
                a, e = max(o0, g0), min(o1, g0 + step - 1)
                out[a - o0 : e - o0 + 1, c0 : c0 + fc] = valid[:, a - g0 : e - g0 + 1].T
    return out, {"nfft": nfft, "step": step, "n_blocks": len(blocks), "filters_per_chunk": fc, "c": c}


@register(
    "filterbank-overlap-save",
    PACKAGE,
    "filter bank + overlap-save convolution; known_delay mode = lag 0 (accuracy only)",
    modes=(KNOWN_DELAY, UNKNOWN_DELAY),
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
    **_: Any,
) -> Result:
    """Peak of the filter-bank CAF computed by overlap-save convolution (known_delay mode: lag 0 only)."""
    freqs = grid.freqs()
    if lags is not None:
        caf2d, plan = caf_filterbank_os(
            ref, rx, freqs, grid.fs, lags, c=c, mem_budget_mb=mem_budget_mb, stages=stages, nfft=nfft
        )
        with stages("post"):
            i, j = argmax_abs_2d(caf2d)
        return Result(float(freqs[j]), float(lags[0] + i), plan, caf2d)
    caf2d, plan = caf_filterbank_os(
        ref, rx, freqs, grid.fs, (0, 0), c=c, mem_budget_mb=mem_budget_mb, stages=stages, nfft=nfft
    )
    with stages("post"):
        caf = caf2d[0]
        k = argmax_abs(caf)
    return Result(float(freqs[k]), None, plan, caf)

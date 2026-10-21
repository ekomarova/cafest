"""filterbank-scipy: the same filter-bank algorithm with scipy.signal.oaconvolve (through the backend) as convolution."""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import PACKAGE, Result, register
from ..core.peak import argmax_abs
from . import common


def caf_filterbank_scipy(ref, rx, freqs, fs, lags=(0, 0), mem_budget_mb=256.0, stages=None):
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = common.check_lags(lags, m, nx)
    o0, o1 = common.out_index(lo, m), common.out_index(hi, m)
    nf = freqs.shape[0]
    out = np.empty((hi - lo + 1, nf), dtype=backend.DTYPE)
    # oaconvolve output per filter is (nx + m - 1); keep the same memory rule as filterbank-overlap-save
    fc = max(1, int(mem_budget_mb * 1024 * 1024 // (3 * 16 * (nx + m - 1))))
    for c0 in range(0, nf, fc):
        fch = freqs[c0 : c0 + fc]
        with common.stage(stages, "pre"):
            h = common.bank(ref, fch, fs)
        with common.stage(stages, "fft"):
            y = backend.oaconvolve(rx[None, :], h, mode="full", axes=-1)
        with common.stage(stages, "post"):
            out[:, c0 : c0 + fc] = y[:, o0 : o1 + 1].T
    return out


@register("filterbank-scipy", PACKAGE, "filter bank (own) + scipy.signal.oaconvolve, mode A uses lag 0")
def filterbank_scipy(s1, s2, grid, *, stages, mem_budget_mb=256.0, **_):
    freqs = grid.freqs()
    caf2d = caf_filterbank_scipy(s1, s2, freqs, grid.fs, (0, 0), mem_budget_mb, stages)
    with stages("post"):
        caf = caf2d[0]
        k = argmax_abs(caf)
    return Result(float(freqs[k]), None, {}, caf)

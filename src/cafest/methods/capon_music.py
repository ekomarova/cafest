"""capon-burg (Capon) and music (MUSIC) refinement of the coarse fft-unpadded estimate on a fine local grid.

References (numbered as in docs/OVERVIEW.md): Capon 1969 [2], Schmidt 1986 [3], Burg 1967 [8], Musicus 1985 [9].

Stage 1: coarse estimate f_c = peak of fft-unpadded (parameter k = block-sum window). Stage 2: pseudo-spectrum of the product
x = rx conj(ref) on f_c +- w with step `step_hz` (config: refine), w = max(halfwidth_hz, halfwidth_min_bins * coarse bin).
Matrix order p: legacy constants N/90 (Capon) and N/110 (MUSIC) unless `order` is given.
No diagonal loading (a pure noise-free tone makes R singular and the solve raises; use finite SNR).
"""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import PACKAGE, Result, methods, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs
from . import spectral


def fine_grid(grid: GridSpec, f_c: float, bin_hz: float, halfwidth_hz: float, halfwidth_min_bins: float, step_hz: float) -> np.ndarray:
    hw = max(halfwidth_hz, halfwidth_min_bins * bin_hz)
    n = int(np.ceil(hw / step_hz))
    return f_c + step_hz * np.arange(-n, n + 1)


def _coarse(s1, s2, grid, stages, k):
    res = methods()["fft-unpadded"].fn(s1, s2, grid, stages=stages, k=k)
    return res.f_hat, res.diagnostics["bin_hz"]


@register("capon-burg", PACKAGE, "Capon refinement around the coarse fft-unpadded peak (mode B: coarse fft-unpadded over lags, then this)", refine=True)
def capon_burg(s1, s2, grid, *, stages, k=1, order=None, acm="sample", halfwidth_hz=50.0, halfwidth_min_bins=1.0, step_hz=0.01, **_):
    n = s1.shape[0]
    f_c, bin_hz = _coarse(s1, s2, grid, stages, k)
    p = int(order) if order is not None else max(2, n // 90)
    with stages("pre"):
        x = s2 * np.conj(s1)
        freqs = fine_grid(grid, f_c, bin_hz, halfwidth_hz, halfwidth_min_bins, step_hz)
    with stages("fft"):
        r = spectral.acm_sample(x, p) if acm == "sample" else None
    if acm == "sample":
        with stages("pre"):
            rm = spectral.toeplitz_hermitian(r)
        with stages("mid"):
            pk = spectral.capon_pseudospectrum(rm, freqs, grid.fs)
    elif acm == "burg":
        with stages("mid"):
            a, perr = spectral.burg(x, p - 1)
            pk = spectral.capon_from_burg(a, perr, freqs, grid.fs)
    else:
        raise ValueError("acm must be 'sample' or 'burg'")
    with stages("post"):
        j = argmax_abs(pk)
    return Result(float(freqs[j]), None, {"coarse_hz": f_c, "bin_hz": bin_hz, "order": p, "acm": acm, "n_fine": int(freqs.shape[0])},
                  pk.astype(backend.DTYPE))


@register("music", PACKAGE, "MUSIC refinement around the coarse fft-unpadded peak (mode B: coarse fft-unpadded over lags, then this)", refine=True)
def music(s1, s2, grid, *, stages, k=1, order=None, q=0.3, nsig=None, driver="svd", halfwidth_hz=50.0, halfwidth_min_bins=1.0,
       step_hz=0.01, **_):
    n = s1.shape[0]
    f_c, bin_hz = _coarse(s1, s2, grid, stages, k)
    p = int(order) if order is not None else max(2, n // 110)
    with stages("pre"):
        x = s2 * np.conj(s1)
        freqs = fine_grid(grid, f_c, bin_hz, halfwidth_hz, halfwidth_min_bins, step_hz)
    with stages("fft"):
        r = spectral.acm_sample(x, p)
    with stages("pre"):
        rm = spectral.toeplitz_hermitian(r)
    with stages("mid"):
        noise, sv, m = spectral.noise_subspace(rm, q=q, nsig=nsig, driver=driver)
        ps = spectral.music_pseudospectrum(noise, freqs, grid.fs)
    with stages("post"):
        j = argmax_abs(ps)
    return Result(float(freqs[j]), None, {"coarse_hz": f_c, "bin_hz": bin_hz, "order": p, "signal_dim": m, "q": q, "driver": driver,
                                          "n_fine": int(freqs.shape[0])}, ps.astype(backend.DTYPE))

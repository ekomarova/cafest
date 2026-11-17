"""parabolic-interp: fft-unpadded, fft-zeropad or czt followed by 3-point parabolic interpolation of |A| around the
peak."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.api import PACKAGE, Result, Stages, methods, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs
from .fft_unpadded import fft_unpadded_spectrum


def parabolic_offset(ym: float, y0: float, yp: float) -> float:
    """Vertex offset (in bins, within (-0.5, 0.5) for a true peak) of the parabola through (-1,ym), (0,y0), (1,yp)."""
    den = ym - 2.0 * y0 + yp
    return 0.0 if den == 0.0 else 0.5 * (ym - yp) / den


@register(
    "parabolic-interp",
    PACKAGE,
    "parabolic interpolation of |A| around the peak of fft-unpadded, fft-zeropad or czt "
    "(unknown_delay mode: coarse fft-unpadded over lags, then this)",
    refine=True,
)
def parabolic_interp(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    base: str = "fft-unpadded",
    k: int = 1,
    **_: Any,
) -> Result:
    """Refine the peak of the `base` method by parabolic interpolation of |A| through the three bins at the peak."""
    if base == "fft-unpadded":
        spec, f = fft_unpadded_spectrum(ref, rx, grid.fs, int(k), stages)
        with stages("post"):
            a = np.abs(spec)
            inband = np.flatnonzero((f >= grid.f_min - 1e-9) & (f <= grid.f_max + 1e-9))
            j = int(inband[int(np.argmax(a[inband]))])
            n = a.shape[0]
            d = parabolic_offset(a[(j - 1) % n], a[j], a[(j + 1) % n])  # the spectrum is periodic
            step = grid.fs / (k * n)
            f_hat = float(f[j] + d * step)
        return Result(f_hat, None, {"coarse_peak_hz": float(f[j]), "offset_bins": d, "bin_hz": step}, spec[inband])
    if base in ("fft-zeropad", "czt"):
        res = methods()[base].fn(ref, rx, grid, stages=stages)
        with stages("post"):
            a = np.abs(res.caf)
            j = argmax_abs(res.caf)
            edge = j == 0 or j == a.shape[0] - 1
            d = 0.0 if edge else parabolic_offset(a[j - 1], a[j], a[j + 1])
            f_hat = float(grid.freqs()[j] + d * grid.df)
        res.f_hat = f_hat
        res.diagnostics.update(offset_bins=d, edge=edge)
        return res
    raise ValueError("base must be 'fft-unpadded', 'fft-zeropad' or 'czt'")

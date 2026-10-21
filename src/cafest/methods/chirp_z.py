"""czt: chirp z-transform on the band [f_min, f_max] with step df (scipy.signal.czt through the backend).

Reference: Rabiner, Schafer and Rader 1969 [7] (numbered as in docs/OVERVIEW.md).
"""

from __future__ import annotations

import numpy as np

from ..core import backend
from ..core.api import LIBRARY, Result, register
from ..core.peak import argmax_abs


@register("czt", LIBRARY, "CZT in the band with step df")
def chirp_z(s1, s2, grid, *, stages, **_):
    with stages("pre"):
        p = s2 * np.conj(s1)
        w = np.exp(-2j * np.pi * grid.df / grid.fs)      # z_m = a * w^{-m}; X_m = sum p[n] z_m^{-n}
        a = np.exp(2j * np.pi * grid.f_min / grid.fs)
    with stages("fft"):
        caf = backend.czt(p, m=grid.n_points, w=w, a=a)
    with stages("post"):
        k = argmax_abs(caf)
    return Result(float(grid.freqs()[k]), None, {}, caf)

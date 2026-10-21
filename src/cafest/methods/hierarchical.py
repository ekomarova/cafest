"""hierarchical: hierarchical search = coarse fft-unpadded (or parabolic-interp on fft-unpadded) then a fine band search by czt (CZT) or filterbank (overlap-save / scipy).

A composition of existing methods. A two-stage search with a fine DFT at a fixed lag is already published (Grin 2023 [11], sec. 2.4; see also
Grin, Ershov, Morozov 2019 [6]), so hierarchical is not presented as a new method.
"""

from __future__ import annotations

import numpy as np

from ..core.api import PACKAGE, Result, methods, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs


@register("hierarchical", PACKAGE, "hierarchical: coarse fft-unpadded/parabolic-interp, fine czt/filterbank in a band around the coarse peak (mode B: coarse fft-unpadded over lags first)",
          refine=True)
def hierarchical(s1, s2, grid, *, stages, coarse="fft-unpadded", fine="czt", k=1, halfwidth_hz=50.0, halfwidth_min_bins=1.0, step_hz=0.01,
       c=2, **_):
    reg = methods()
    if coarse == "fft-unpadded":
        cres = reg["fft-unpadded"].fn(s1, s2, grid, stages=stages, k=k)
    elif coarse == "parabolic-interp":
        cres = reg["parabolic-interp"].fn(s1, s2, grid, stages=stages, base="fft-unpadded", k=k)
    else:
        raise ValueError("coarse must be 'fft-unpadded' or 'parabolic-interp'")
    bin_hz = cres.diagnostics["bin_hz"]
    hw = max(halfwidth_hz, halfwidth_min_bins * bin_hz)
    npts = int(np.ceil(hw / step_hz))
    f_lo = cres.f_hat - npts * step_hz
    fgrid = GridSpec(grid.fs, f_lo, f_lo + 2 * npts * step_hz, step_hz)
    if fine == "czt":
        fres = reg["czt"].fn(s1, s2, fgrid, stages=stages)
    elif fine in ("filterbank-overlap-save", "filterbank-scipy"):
        fres = reg[fine].fn(s1, s2, fgrid, stages=stages, **({"c": c} if fine == "filterbank-overlap-save" else {}))
    else:
        raise ValueError("fine must be 'czt', 'filterbank-overlap-save' or 'filterbank-scipy'")
    return Result(fres.f_hat, None, {"coarse_hz": cres.f_hat, "bin_hz": bin_hz, "fine": fine, "coarse": coarse,
                                     "n_fine": fgrid.n_points}, fres.caf)

"""hierarchical: hierarchical search = coarse fft-unpadded (or parabolic-interp on fft-unpadded) then a fine band search
by czt (CZT) or filterbank (overlap-save / scipy).

Two-stage search after Grin, Ershov and Morozov 2019.
"""

from __future__ import annotations

import numpy as np

from ..core.api import Result, Stages, methods, register
from ..core.grid import GridSpec


@register(
    "hierarchical",
    "hierarchical: coarse fft-unpadded/parabolic-interp, fine czt/filterbank in a band around the coarse peak "
    "(with lags: coarse search first)",
    refine=True,
)
def hierarchical(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    coarse: str = "fft-unpadded",
    fine: str = "czt",
    k: int = 1,
    halfwidth_hz: float = 50.0,
    halfwidth_min_bins: float = 1.0,
    step_hz: float = 0.01,
    c: int = 2,
) -> Result:
    """Coarse estimate, then a fine search on a narrow band around it.

    Run through ``cafest.estimate("hierarchical", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search finds
    the lag first.

    Parameters
    ----------
    coarse : {"fft-unpadded", "parabolic-interp"}, optional
        Method of the coarse step. Default: "fft-unpadded".
    fine : {"czt", "filterbank-overlap-save", "filterbank-scipy"}, optional
        Method of the fine step, run on the band. Default: "czt".
    k : int, optional
        Block-sum length of the coarse fft-unpadded step. Default: 1.
    halfwidth_hz : float, optional
        Half-width of the fine band around the coarse peak, Hz. Default: 50.0.
    halfwidth_min_bins : float, optional
        The half-width is at least this many coarse bins. Default: 1.0.
    step_hz : float, optional
        Step of the fine grid, Hz. Default: 0.01. The fine band is at least `halfwidth_min_bins` coarse bins (fs/N)
        wide, so for a high sampling rate or a short signal the grid, and the cost, grow; in a one-off check at
        fs = 6 MHz, N = 10000, step_hz = 0.1 restored the cost without a noticeable loss of accuracy.
    c : int, optional
        Section length factor for fine="filterbank-overlap-save". Default: 2.

    Returns
    -------
    Result
        `caf`: the CAF on the fine grid. diagnostics: coarse_hz, bin_hz, fine, coarse, n_fine.

    Raises
    ------
    ValueError
        For an unknown `coarse` or `fine`.

    Notes
    -----
    The half-width of the band is max(halfwidth_hz, halfwidth_min_bins * coarse bin).

    Examples
    --------
    >>> cafest.estimate("hierarchical", ref, rx, grid, fine="czt").f_hat
    """
    reg = methods()
    if coarse == "fft-unpadded":
        cres = reg["fft-unpadded"].fn(ref, rx, grid, stages=stages, k=k)
    elif coarse == "parabolic-interp":
        cres = reg["parabolic-interp"].fn(ref, rx, grid, stages=stages, base="fft-unpadded", k=k)
    else:
        raise ValueError(f"coarse must be 'fft-unpadded' or 'parabolic-interp', got {coarse!r}")
    bin_hz = cres.diagnostics["bin_hz"]
    hw = max(halfwidth_hz, halfwidth_min_bins * bin_hz)
    npts = int(np.ceil(hw / step_hz))
    f_lo = cres.f_hat - npts * step_hz
    fgrid = GridSpec(grid.fs, f_lo, f_lo + 2 * npts * step_hz, step_hz)
    if fine == "czt":
        fres = reg["czt"].fn(ref, rx, fgrid, stages=stages)
    elif fine in ("filterbank-overlap-save", "filterbank-scipy"):
        fres = reg[fine].fn(ref, rx, fgrid, stages=stages, **({"c": c} if fine == "filterbank-overlap-save" else {}))
    else:
        raise ValueError(f"fine must be 'czt', 'filterbank-overlap-save' or 'filterbank-scipy', got {fine!r}")
    return Result(
        fres.f_hat,
        None,
        {"coarse_hz": cres.f_hat, "bin_hz": bin_hz, "fine": fine, "coarse": coarse, "n_fine": fgrid.n_points},
        fres.caf,
    )

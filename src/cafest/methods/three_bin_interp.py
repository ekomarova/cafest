"""three-bin-interp: standard three-bin frequency interpolation formulas applied to the unpadded spectrum of
fft-unpadded.

These are STANDARD formulas from the literature (references numbered as in docs/OVERVIEW.md), not new methods:
  jacobsen    delta = Re{ (R[k-1] - R[k+1]) / (2 R[k] - R[k-1] - R[k+1]) }
              (Jacobsen and Kootsookos 2007 [4]; the formula is taken as quoted in Candan 2011 [5], Table I, and was
              not checked against the original)
  candan      delta = tan(pi/N)/(pi/N) * (the Jacobsen expression)
              (Candan 2011 [5], Table I)
  logparabola delta = 0.5 (ln|R[k-1]| - ln|R[k+1]|) / (ln|R[k-1]| - 2 ln|R[k]| + ln|R[k+1]|)
              (parabola through ln|R|; exact for a Gaussian peak)
R[k] are the complex DFT samples around the peak k (circular neighbours); delta is in bins of the N-point DFT of the
K-block sums (N = floor(len/K)); f = f[k] + delta * fs/(K N). The Jacobsen/Candan derivations assume a rectangular
window and an N-point DFT of N samples WITHOUT zero padding, so they are applied to fft-unpadded only.
"""

from __future__ import annotations

import numpy as np

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec
from .fft_unpadded import fft_unpadded_spectrum

VARIANTS = ("jacobsen", "candan", "logparabola")


def jacobsen_offset(rm: complex, r0: complex, rp: complex) -> float:
    """Jacobsen peak offset in bins from the complex values at bins -1, 0, +1."""
    return float(((rm - rp) / (2.0 * r0 - rm - rp)).real)


def candan_offset(rm: complex, r0: complex, rp: complex, n: int) -> float:
    """Candan peak offset in bins: the Jacobsen offset scaled for an n-point spectrum."""
    return float(np.tan(np.pi / n) / (np.pi / n) * jacobsen_offset(rm, r0, rp))


def logparabola_offset(rm: complex, r0: complex, rp: complex) -> float:
    """Peak offset in bins from a parabola through log|A| at bins -1, 0, +1 (exact for a Gaussian peak)."""
    lm, l0, lp = np.log(abs(rm)), np.log(abs(r0)), np.log(abs(rp))
    den = lm - 2.0 * l0 + lp
    return 0.0 if den == 0.0 else float(0.5 * (lm - lp) / den)


@register(
    "three-bin-interp",
    "three-bin interpolation (Jacobsen / Candan / log-parabola) on the unpadded fft-unpadded spectrum "
    "(with lags: coarse search first)",
    refine=True,
)
def three_bin_interp(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    variant: str = "candan",
    k: int = 1,
) -> Result:
    """Refine the fft-unpadded peak with a three-bin interpolation formula.

    Run through ``cafest.estimate("three-bin-interp", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search
    finds the lag first.

    Parameters
    ----------
    variant : {"jacobsen", "candan", "logparabola"}, optional
        Interpolation formula (see the module docstring). Default: "candan".
    k : int, optional
        Block-sum length of fft-unpadded. Default: 1.

    Returns
    -------
    Result
        `caf`: the in-band spectrum. diagnostics: coarse_peak_hz, offset_bins, bin_hz, variant.

    Raises
    ------
    ValueError
        For an unknown `variant`.

    Notes
    -----
    The formulas assume an N-point DFT of N samples without zero padding, so they are applied to fft-unpadded only.

    Examples
    --------
    >>> cafest.estimate("three-bin-interp", ref, rx, grid, variant="jacobsen").f_hat
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    spec, f = fft_unpadded_spectrum(ref, rx, grid.fs, int(k), stages)
    n = spec.shape[0]
    with stages("post"):
        a = np.abs(spec)
        inband = np.flatnonzero((f >= grid.f_min - 1e-9) & (f <= grid.f_max + 1e-9))
        j = int(inband[int(np.argmax(a[inband]))])
        rm, r0, rp = spec[(j - 1) % n], spec[j], spec[(j + 1) % n]  # the spectrum is periodic
        if variant == "jacobsen":
            d = jacobsen_offset(rm, r0, rp)
        elif variant == "candan":
            d = candan_offset(rm, r0, rp, n)
        else:
            d = logparabola_offset(rm, r0, rp)
        step = grid.fs / (k * n)
        f_hat = float(f[j] + d * step)
    return Result(
        f_hat, None, {"coarse_peak_hz": float(f[j]), "offset_bins": d, "bin_hz": step, "variant": variant}, spec[inband]
    )

"""dtft-newton: Newton's method on the derivative of |A(f)|^2 near the peak of the unpadded spectrum.

The frequency is continuous: there is no fine grid, so the error is not limited by a step and the cost does not depend
on the width of the search band. The result is not clipped to the grid.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec, inband_indices
from .fft_unpadded import fft_unpadded_spectrum
from .parabolic_interp import parabolic_offset


def _power_and_derivatives(
    z: np.ndarray, m: np.ndarray, m2: np.ndarray, f: float, fs: float
) -> tuple[float, float, float]:
    """P(f) = |A(f)|^2 of the product z[k] and its first and second derivative in Hz.

    A(f) = sum z[k] exp(-2j*pi*f*m[k]/fs); then A' = c * sum m z e and A'' = c^2 * sum m^2 z e with c = -2j*pi/fs.
    """
    x = z * np.exp((-2j * np.pi * f / fs) * m)
    s0 = x.sum()
    s1 = complex(m @ x.real, m @ x.imag)
    s2 = complex(m2 @ x.real, m2 @ x.imag)
    c = -2j * np.pi / fs
    d1, d2 = c * s1, c * c * s2
    p0 = s0.real**2 + s0.imag**2
    p1 = 2.0 * (s0.conjugate() * d1).real
    p2 = 2.0 * (abs(d1) ** 2 + (s0.conjugate() * d2).real)
    return float(p0), float(p1), float(p2)


def refine_peak(
    z: np.ndarray, fs: float, f_start: float, f_lo: float, f_hi: float, tol_hz: float, max_iter: int
) -> tuple[float, int, bool]:
    """Local maximum of |sum z[k] exp(-2j*pi*f*k/fs)|^2 in [f_lo, f_hi]: (frequency in Hz, iterations, fallback).

    Newton's method on the derivative from `f_start`. A step is accepted only where the curvature is negative and the
    new point stays in [f_lo, f_hi]; otherwise, or after `max_iter` steps without convergence, a derivative-free
    bounded search of the interval takes over (fallback is then True). Newton stops when a step is shorter than
    `tol_hz`.
    """
    # The modulus is unchanged by a time shift, so counting the samples from the middle keeps the weighted sums small.
    m = np.arange(z.shape[0]) - 0.5 * (z.shape[0] - 1)
    m2 = m * m
    f = min(max(f_start, f_lo), f_hi)
    for i in range(1, max_iter + 1):
        _, p1, p2 = _power_and_derivatives(z, m, m2, f, fs)
        if not (math.isfinite(p1) and math.isfinite(p2) and p2 < 0.0):
            break
        f_new = f - p1 / p2
        if not f_lo <= f_new <= f_hi:
            break
        step, f = abs(f_new - f), f_new
        if step < tol_hz:
            return f, i, False
    centre = 0.5 * (f_lo + f_hi)  # an offset from the centre keeps the search tolerance relative to a small number
    found = minimize_scalar(
        lambda d: -_power_and_derivatives(z, m, m2, centre + d, fs)[0],
        bounds=(f_lo - centre, f_hi - centre),
        method="bounded",
        options={"xatol": tol_hz},
    )
    return float(centre + found.x), int(found.nfev), True


@register(
    "dtft-newton",
    "Newton's method on the derivative of |A|^2 near the peak of fft-unpadded (with lags: coarse search first)",
    refine=True,
)
def dtft_newton(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    k: int = 1,
    tol_hz: float = 1e-6,
    max_iter: int = 20,
) -> Result:
    """Continuous maximum of the CAF near the peak of the unpadded spectrum, frequency in Hz.

    Run through ``cafest.estimate("dtft-newton", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search finds
    the lag first. The coarse step is the unpadded spectrum: the strongest in-band bin gives the search interval, one
    coarse bin on each side, and the vertex of the parabola through that bin and its two neighbours (as in
    parabolic-interp) gives the start. The maximum of |A(f)|^2 is then found by Newton's method on its derivative,
    computed from the product rx * conj(ref) at full rate (`k` affects only the coarse step). Without noise the result
    is exact for a tone that fills the frame.

    The result is not clipped to the grid: when the true peak lies just outside the band, the result can too, by up to
    one coarse bin.

    Parameters
    ----------
    k : int, optional
        Block-sum length of the coarse fft-unpadded step. Default: 1.
    tol_hz : float, optional
        Newton stops when a step is shorter than this, Hz; the convergence is quadratic, so the error is far smaller.
        Default: 1e-6.
    max_iter : int, optional
        Largest number of Newton steps before the bounded search takes over. Default: 20.

    Returns
    -------
    Result
        `caf`: the coarse in-band spectrum. diagnostics: coarse_hz (strongest in-band bin), start_hz (where Newton
        starts), bin_hz, n_iter (Newton steps, or evaluations of |A|^2 in the fallback), fallback (True when the
        bounded search was used).

    Raises
    ------
    ValueError
        For `tol_hz` that is not a positive finite number or `max_iter` below 1.

    Examples
    --------
    >>> cafest.estimate("dtft-newton", ref, rx, grid).f_hat
    """
    if not (math.isfinite(tol_hz) and tol_hz > 0.0):
        raise ValueError(f"tol_hz must be a positive finite number, got {tol_hz}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    k = int(k)
    spec, f = fft_unpadded_spectrum(ref, rx, grid.fs, k, stages)
    with stages("post"):
        a = np.abs(spec)
        inband = inband_indices(f, grid)
        j = int(inband[int(np.argmax(a[inband]))])
        n = a.shape[0]
        bin_hz = grid.fs / (k * n)
        peak_hz = float(f[j])
        below, above = a[(j - 1) % n], a[(j + 1) % n]  # the spectrum is periodic
        if a[j] >= below and a[j] >= above:
            start_hz = peak_hz + parabolic_offset(below, a[j], above) * bin_hz
        else:
            # The strongest in-band bin is at the band edge and a stronger bin lies outside it: the parabola would not
            # have its vertex at a peak, so start half a bin towards the stronger neighbour.
            start_hz = peak_hz + (0.5 if above > below else -0.5) * bin_hz
        z = rx * np.conj(ref)
        f_hat, n_iter, fallback = refine_peak(
            z, grid.fs, start_hz, peak_hz - bin_hz, peak_hz + bin_hz, float(tol_hz), int(max_iter)
        )
    diagnostics = {
        "coarse_hz": peak_hz,
        "start_hz": start_hz,
        "bin_hz": bin_hz,
        "n_iter": n_iter,
        "fallback": fallback,
    }
    return Result(f_hat, None, diagnostics, spec[inband])

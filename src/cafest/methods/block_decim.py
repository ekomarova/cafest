"""block-decim: block-decimated cross-ambiguity function (published method, implemented from its description).

Source: Loginov et al. 2013 [1], after Stein 1981 [10]; references are numbered
as in docs/OVERVIEW.md. The implementation follows the algorithm description:
  r_n[k] = rx[k+n] conj(ref[k])                       (sign convention: the peak is at +shift)
  rn[l]  = sum_{j<d} r_n[l d + j],  l = 0..L-1, L = floor(M/d)      (non-overlapping blocks, rectangular window)
  Q(n,m) = FFT_{L'}{rn[l]}, zero padded to L' = fs/(d*df) so the bins fall on the grid (like fft-zeropad, but after
  decimation).
All lags at once: S0 = conj(ref) cut into L rows of d samples; for every offset rho = 0..d-1 the
products P = S0 @ X_rho^T (X_rho = rx cut into blocks starting at rho) hold rn for the lags n = q d + rho on their
diagonals q; diagonals are gathered into rows and transformed by one batched FFT. Only the band of P that the
lag window needs is computed, in row blocks sized from the memory budget. The approximation exp(-j 2 pi f j/fs) ~ 1
inside a block needs |df| d / fs << 1 (sinc loss sin(pi f d/fs) / (d sin(pi f/fs))); the band must lie inside
+-fs/(2d). d = 1 is the exact CAF.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

import numpy as np
import scipy.fft

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs_2d
from . import common


def _diag_shift(q: int) -> int:
    """Diagonal of P that holds lag block q (hook for mutation tests)."""
    return q


def caf_blockdecim(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    d: int,
    lags: tuple[int, int],
    mem_budget_mb: float = 256.0,
    row_block: int | None = None,
    stages: Stages | None = None,
) -> tuple[np.ndarray, dict]:
    """Block-decimated CAF (n_lags, F) for the lag window and the grid, plus a plan dict (d, L, Lp, row_block_max,
    p_matrix_bytes_max, alias_limit_hz); d = 1 is the exact CAF."""
    m, nx = ref.shape[0], rx.shape[0]
    lo, hi = common.check_lags(lags, m, nx)
    d = int(d)
    if d < 1 or m // d < 1:
        raise ValueError("d must satisfy 1 <= d <= len(ref)")
    n_blocks = m // d
    lp = grid.fs / (d * grid.df)
    if abs(lp - round(lp)) > 1e-9:
        raise ValueError(f"fs/(d*df) = {lp} is not an integer: zero padding cannot hit the grid")
    lp = int(round(lp))
    if lp < n_blocks:
        raise ValueError(f"fs/(d*df) = {lp} < L = {n_blocks}: df is coarser than the decimated resolution")
    nyq = grid.fs / (2.0 * d)
    if max(abs(grid.f_min), abs(grid.f_max)) > nyq + 1e-9:
        raise ValueError(f"band exceeds +-fs/(2d) = {nyq} Hz: aliasing after decimation")
    q0 = grid.f_min / grid.df
    if abs(q0 - round(q0)) > 1e-9:
        raise ValueError("f_min must be a multiple of df")
    band = (int(round(q0)) + np.arange(grid.n_points)) % lp

    def tick(name: str) -> AbstractContextManager[Any]:
        return common.stage(stages, name)

    left = max(0, -lo)
    s_lo, s_hi = lo + left, hi + left  # shifts into the padded rx, >= 0
    need = ((s_hi // d) + n_blocks + 1) * d + d
    right = max(0, need - (left + nx))
    n_lags = hi - lo + 1
    caf = np.empty((n_lags, grid.n_points), dtype=np.complex128)
    with tick("pre"):
        xp = np.concatenate([np.zeros(left, np.complex128), rx, np.zeros(right, np.complex128)])
        c0 = np.ascontiguousarray(common.conj_ref(ref)[: n_blocks * d].reshape(n_blocks, d))  # S0
    max_p_bytes = 0
    for rho in range(d):
        q_lo = -((rho - s_lo) // d)  # ceil((s_lo - rho) / d)
        q_hi = (s_hi - rho) // d
        if q_hi < q_lo:
            continue
        qs = np.arange(q_lo, q_hi + 1)
        nq = qs.shape[0]
        span = q_hi - q_lo
        budget_elems = mem_budget_mb * 1024 * 1024 / (2 * 16)
        lc = row_block or max(1, int((-span + np.sqrt(span * span + 4.0 * budget_elems)) / 2.0))
        lc = min(lc, n_blocks)
        with tick("pre"):
            xb = xp[rho : rho + (q_hi + n_blocks) * d].reshape(q_hi + n_blocks, d)  # X_rho blocks b = 0 .. q_hi+L-1
            rn = np.empty((nq, n_blocks), dtype=np.complex128)
        for l0 in range(0, n_blocks, lc):
            l1 = min(n_blocks, l0 + lc)
            with tick("mid"):
                xc = xb[l0 + q_lo : l1 + q_hi]  # columns b in [l0 + q_lo, l1 - 1 + q_hi]
                p = c0[l0:l1] @ np.ascontiguousarray(xc.T)  # (l1-l0, width)
                max_p_bytes = max(max_p_bytes, p.nbytes)
                ll = np.arange(l1 - l0)
                cols = ll[None, :] + (_diag_shift(qs) - q_lo)[:, None]
                rn[:, l0:l1] = p[ll[None, :], cols]  # gather diagonals q into rows
        t_rows = qs * d + rho - left - lo  # output rows of these lags
        step = common.lags_per_chunk(lp, mem_budget_mb)
        for r0 in range(0, nq, step):
            r1 = min(nq, r0 + step)
            with tick("fft"):
                spec = scipy.fft.fft(rn[r0:r1], n=lp, axis=1)
            with tick("post"):
                caf[t_rows[r0:r1]] = spec[:, band]
    return caf, {
        "d": d,
        "L": n_blocks,
        "Lp": lp,
        "row_block_max": None,
        "p_matrix_bytes_max": int(max_p_bytes),
        "alias_limit_hz": nyq,
    }


@register(
    "block-decim",
    "block-decimated CAF with matrix product (Loginov et al. 2013 [1]); d = 1 is the exact CAF",
    lag_search=True,
)
def block_decim(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    d: int = 8,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
    row_block: int | None = None,
) -> Result:
    """Frequency shift from the block-decimated CAF.

    Run through ``cafest.estimate("block-decim", ref, rx, grid, d=...)``. The peak of the lag-0 row, or with `lags` the
    maximum over the lag window.

    Parameters
    ----------
    d : int, optional
        Block length (decimation); d = 1 is the exact CAF. Default: 8.
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. Default: 256.0.
    row_block : int, optional
        Rows of the product computed at once. Default: None (chosen from the memory budget).

    Returns
    -------
    Result
        `caf`: the CAF on the grid. diagnostics: d, L, Lp, row_block_max, p_matrix_bytes_max, alias_limit_hz.

    Raises
    ------
    ValueError
        Unless fs/(d*df) is an integer >= floor(len(ref)/d), f_min is a multiple of df and the band lies inside
        [-fs/(2d), fs/(2d)] (aliasing after decimation).

    Notes
    -----
    The peak is attenuated by sin(pi f d/fs) / (d sin(pi f/fs)) at the tone frequency f, so a large `d` suits only
    small shifts.

    Examples
    --------
    >>> cafest.estimate("block-decim", ref, rx, grid, d=4).f_hat
    """
    search_lags = lags is not None
    caf2d, plan = caf_blockdecim(ref, rx, grid, d, lags if search_lags else (0, 0), mem_budget_mb, row_block, stages)
    freqs = grid.freqs()
    with stages("post"):
        i, j = argmax_abs_2d(caf2d)
    return Result(float(freqs[j]), lags[0] + i if search_lags else None, plan, caf2d if search_lags else caf2d[0])

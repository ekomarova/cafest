"""capon-burg, capon-sample (Capon) and music (MUSIC): refinement of the coarse fft-unpadded estimate on a fine grid.

Capon 1969, Schmidt 1986, Burg 1967, Musicus 1985. Stage 1: the coarse estimate f_c, the peak of fft-unpadded. Stage 2:
the pseudo-spectrum of rx conj(ref) on f_c +- w with step `step_hz`, w = max(halfwidth_hz, halfwidth_min_bins * coarse
bin). The default matrix order is a fixed fraction of N (FROZEN_ORDER_FRAC), chosen by a scan on a development data set
before the evaluation runs.
"""

from __future__ import annotations

import numpy as np

from .. import pseudospectra
from ..core.api import Result, Stages, methods, register
from ..core.grid import GridSpec
from ..core.peak import argmax_abs


def fine_grid(
    grid: GridSpec, f_c: float, bin_hz: float, halfwidth_hz: float, halfwidth_min_bins: float, step_hz: float
) -> np.ndarray:
    """Fine frequency grid f_c +- w with step step_hz (w = max(halfwidth_hz, halfwidth_min_bins * bin_hz))."""
    hw = max(halfwidth_hz, halfwidth_min_bins * bin_hz)
    n = int(np.ceil(hw / step_hz))
    return f_c + step_hz * np.arange(-n, n + 1)


def _coarse(ref: np.ndarray, rx: np.ndarray, grid: GridSpec, stages: Stages, k: int) -> tuple[float, float]:
    """Coarse fft-unpadded estimate (Hz) and its bin width (Hz)."""
    res = methods()["fft-unpadded"].fn(ref, rx, grid, stages=stages, k=k)
    return res.f_hat, res.diagnostics["bin_hz"]


# Chosen by a scan on a development data set, rule fixed before the scan (tools/experiments/sweep_parameter.py).
FROZEN_ORDER_FRAC = {
    "capon-burg": 0.005,
    "capon-sample": 0.05,
    "music": 0.05,
}
CODE_VARIANT_ORDER_DIVISOR = {
    "capon-burg": 90,
    "capon-sample": 90,
    "music": 110,
}  # orders N/90, N/110 of an earlier implementation (code variant)


def _order(method: str, n: int, order: int | None, order_frac: float | None, code_variant: bool) -> int:
    """Matrix order: explicit `order`; else round(order_frac * N); else the earlier implementation's constant if
    code_variant; else the default fraction of N."""
    if order is not None:
        return int(order)
    if order_frac is not None:
        return max(2, int(round(float(order_frac) * n)))
    if code_variant:
        return max(2, n // CODE_VARIANT_ORDER_DIVISOR[method])
    return max(2, int(round(FROZEN_ORDER_FRAC[method] * n)))


def _capon_burg(
    method: str,
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    stages: Stages,
    k: int,
    order: int | None,
    order_frac: float | None,
    code_variant: bool,
    acm: str,
    halfwidth_hz: float,
    halfwidth_min_bins: float,
    step_hz: float,
) -> Result:
    """Capon refinement shared by capon-burg (acm='burg') and capon-sample (acm='sample')."""
    n = ref.shape[0]
    f_c, bin_hz = _coarse(ref, rx, grid, stages, k)
    p = _order(method, n, order, order_frac, code_variant)
    with stages("pre"):
        x = rx * np.conj(ref)
        freqs = fine_grid(grid, f_c, bin_hz, halfwidth_hz, halfwidth_min_bins, step_hz)
    if acm == "sample":
        with stages("fft"):
            r = pseudospectra.acm_sample(x, p)
        with stages("pre"):
            rm = pseudospectra.toeplitz_hermitian(r)
        with stages("mid"):
            pk = pseudospectra.capon_pseudospectrum(rm, freqs, grid.fs)
    elif acm == "burg":
        with stages("mid"):
            pk = pseudospectra.capon_burg_pseudospectrum(x, p, freqs, grid.fs)
    else:
        raise ValueError("acm must be 'sample' or 'burg'")
    with stages("post"):
        j = argmax_abs(pk)
    return Result(
        float(freqs[j]),
        None,
        {"coarse_hz": f_c, "bin_hz": bin_hz, "order": p, "acm": acm, "n_fine": int(freqs.shape[0])},
        pk.astype(np.complex128),
    )


@register(
    "capon-burg",
    "Capon (Burg AR + Musicus formula) around the coarse fft-unpadded peak (with lags: coarse search first)",
    refine=True,
)
def capon_burg(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    k: int = 1,
    order: int | None = None,
    order_frac: float | None = None,
    code_variant: bool = False,
    acm: str = "burg",
    halfwidth_hz: float = 50.0,
    halfwidth_min_bins: float = 1.0,
    step_hz: float = 0.01,
) -> Result:
    """Capon pseudo-spectrum from a Burg AR fit on a fine grid around the coarse peak.

    Run through ``cafest.estimate("capon-burg", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search finds
    the lag first.

    Parameters
    ----------
    k : int, optional
        Block-sum length of the coarse fft-unpadded step. Default: 1.
    order : int, optional
        Matrix order (Burg AR order). Default: None (`order_frac` of len(ref), else 0.005 of len(ref)).
    order_frac : float, optional
        Matrix order as a fraction of len(ref), used when `order` is None. On a dev set the error stopped improving
        from about 0.01; the default 0.005 is the cheapest fraction within 10% of the best. Default: None.
    code_variant : bool, optional
        Use the order len(ref) // 90 of an earlier implementation, for comparison. Default: False.
    acm : {"burg", "sample"}, optional
        Autocorrelation model; "sample" gives capon-sample. Default: "burg".
    halfwidth_hz : float, optional
        Half-width of the fine band around the coarse peak, Hz. Default: 50.0.
    halfwidth_min_bins : float, optional
        The half-width is at least this many coarse bins. Default: 1.0.
    step_hz : float, optional
        Step of the fine grid, Hz. Default: 0.01.

    Returns
    -------
    Result
        `caf`: the pseudo-spectrum on the fine grid. diagnostics: coarse_hz, bin_hz, order, acm, n_fine.

    Raises
    ------
    ValueError
        For an unknown `acm`.

    Notes
    -----
    No diagonal loading: a noise-free tone makes the matrix singular and the solve raises; use a finite SNR.

    Examples
    --------
    >>> cafest.estimate("capon-burg", ref, rx, grid, order=50).f_hat
    """
    return _capon_burg(
        "capon-burg",
        ref,
        rx,
        grid,
        stages,
        k,
        order,
        order_frac,
        code_variant,
        acm,
        halfwidth_hz,
        halfwidth_min_bins,
        step_hz,
    )


@register(
    "capon-sample",
    "Capon from the biased sample autocorrelation matrix (as in an earlier implementation), reported separately",
    refine=True,
)
def capon_sample(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    k: int = 1,
    order: int | None = None,
    order_frac: float | None = None,
    code_variant: bool = False,
    halfwidth_hz: float = 50.0,
    halfwidth_min_bins: float = 1.0,
    step_hz: float = 0.01,
) -> Result:
    """Capon pseudo-spectrum from the biased sample autocorrelation matrix on a fine grid around the coarse peak.

    Run through ``cafest.estimate("capon-sample", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search
    finds the lag first.

    Parameters
    ----------
    k : int, optional
        Block-sum length of the coarse fft-unpadded step. Default: 1.
    order : int, optional
        Matrix order. Default: None (`order_frac` of len(ref), else 0.05 of len(ref)).
    order_frac : float, optional
        Matrix order as a fraction of len(ref), used when `order` is None. A larger order gives a sharper
        pseudo-spectrum and a smaller error, at a cost that grows roughly as order**2 per grid point. The default
        0.05 is the largest fraction tried on a dev set (the error was still falling there), not a proven optimum;
        for other N or SNR set `order_frac` or `order` yourself. Default: None.
    code_variant : bool, optional
        Use the order len(ref) // 90 of an earlier implementation, for comparison. Default: False.
    halfwidth_hz : float, optional
        Half-width of the fine band around the coarse peak, Hz. Default: 50.0.
    halfwidth_min_bins : float, optional
        The half-width is at least this many coarse bins. Default: 1.0.
    step_hz : float, optional
        Step of the fine grid, Hz. Default: 0.01.

    Returns
    -------
    Result
        `caf`: the pseudo-spectrum on the fine grid. diagnostics: coarse_hz, bin_hz, order, acm, n_fine.

    Notes
    -----
    No diagonal loading: a noise-free tone makes the matrix singular and the solve raises; use a finite SNR.

    Examples
    --------
    >>> cafest.estimate("capon-sample", ref, rx, grid, order=50).f_hat
    """
    return _capon_burg(
        "capon-sample",
        ref,
        rx,
        grid,
        stages,
        k,
        order,
        order_frac,
        code_variant,
        "sample",
        halfwidth_hz,
        halfwidth_min_bins,
        step_hz,
    )


@register(
    "music",
    "MUSIC refinement around the coarse fft-unpadded peak (with lags: coarse search first)",
    refine=True,
)
def music(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    k: int = 1,
    order: int | None = None,
    order_frac: float | None = None,
    code_variant: bool = False,
    q: float = 0.3,
    nsig: int | None = None,
    driver: str = "svd",
    halfwidth_hz: float = 50.0,
    halfwidth_min_bins: float = 1.0,
    step_hz: float = 0.01,
) -> Result:
    """MUSIC pseudo-spectrum on a fine grid around the coarse peak.

    Run through ``cafest.estimate("music", ref, rx, grid, ...)``. With `lags` a coarse fft-unpadded search finds the
    lag first.

    Parameters
    ----------
    k : int, optional
        Block-sum length of the coarse fft-unpadded step. Default: 1.
    order : int, optional
        Matrix order, larger than the signal dimension. Default: None (`order_frac` of len(ref), else 0.05 of
        len(ref)).
    order_frac : float, optional
        Matrix order as a fraction of len(ref), used when `order` is None. A larger order gives a sharper
        pseudo-spectrum and a smaller error, at a cost that grows roughly as order**2 per grid point. The default
        0.05 is the largest fraction tried on a dev set (the error was still falling there), not a proven optimum;
        for other N or SNR set `order_frac` or `order` yourself. Default: None.
    code_variant : bool, optional
        Use the order len(ref) // 110 of an earlier implementation, for comparison. Default: False.
    q : float, optional
        Threshold of the signal dimension, used when `nsig` is None: the number of singular values at or above
        s_min + q * (s_max - s_min). Default: 0.3.
    nsig : int, optional
        Signal dimension, 1 <= nsig < order. Default: None (decided by `q`).
    driver : {"svd", "eigh"}, optional
        Decomposition of the autocorrelation matrix. Default: "svd".
    halfwidth_hz : float, optional
        Half-width of the fine band around the coarse peak, Hz. Default: 50.0.
    halfwidth_min_bins : float, optional
        The half-width is at least this many coarse bins. Default: 1.0.
    step_hz : float, optional
        Step of the fine grid, Hz. Default: 0.01.

    Returns
    -------
    Result
        `caf`: the pseudo-spectrum on the fine grid.
        diagnostics: coarse_hz, bin_hz, order, signal_dim, q, driver, n_fine.

    Raises
    ------
    ValueError
        For an unknown `driver` or an invalid signal dimension.

    Examples
    --------
    >>> cafest.estimate("music", ref, rx, grid, order=50, nsig=1).f_hat
    """
    n = ref.shape[0]
    f_c, bin_hz = _coarse(ref, rx, grid, stages, k)
    p = _order("music", n, order, order_frac, code_variant)
    with stages("pre"):
        x = rx * np.conj(ref)
        freqs = fine_grid(grid, f_c, bin_hz, halfwidth_hz, halfwidth_min_bins, step_hz)
    with stages("fft"):
        r = pseudospectra.acm_sample(x, p)
    with stages("pre"):
        rm = pseudospectra.toeplitz_hermitian(r)
    with stages("mid"):
        noise, sv, m = pseudospectra.noise_subspace(rm, q=q, nsig=nsig, driver=driver)
        ps = pseudospectra.music_pseudospectrum(noise, freqs, grid.fs)
    with stages("post"):
        j = argmax_abs(ps)
    return Result(
        float(freqs[j]),
        None,
        {
            "coarse_hz": f_c,
            "bin_hz": bin_hz,
            "order": p,
            "signal_dim": m,
            "q": q,
            "driver": driver,
            "n_fine": int(freqs.shape[0]),
        },
        ps.astype(np.complex128),
    )

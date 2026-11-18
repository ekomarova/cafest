"""fft-unpadded: spectrum of the product rx * conj(ref) without zero padding, the coarse start of the refiners.

The product is first summed over blocks of K samples (K = 1: none): a tone adds up coherently and noise does not, so
the SNR rises. The N // K point FFT has bins about fs / N wide.
"""

from __future__ import annotations

import numpy as np
import scipy.fft

from ..core.api import Result, Stages, register
from ..core.grid import GridSpec, coarse_freqs
from ..core.lags import lag_products, lags_per_chunk
from ..core.peak import argmax_abs_2d


def fft_unpadded_spectrum(
    ref: np.ndarray, rx: np.ndarray, fs: float, k: int, stages: Stages
) -> tuple[np.ndarray, np.ndarray]:
    """Full spectrum of the K-window sums of rx*conj(ref) and its frequency axis (sampling rate fs/K)."""
    n = ref.shape[0] // k
    if n < 2:
        raise ValueError("K too large for the signal length")
    with stages("pre"):
        p = rx * np.conj(ref)
        r = p[: n * k].reshape(n, k).sum(axis=1)  # sum inside each block of K
    with stages("fft"):
        spec = scipy.fft.fft(r)  # length n, no zero padding
    return spec, coarse_freqs(n, fs / k)


def _inband(f: np.ndarray, grid: GridSpec) -> np.ndarray:
    idx = np.flatnonzero((f >= grid.f_min - 1e-9) & (f <= grid.f_max + 1e-9))
    if idx.size == 0:
        raise ValueError("no FFT bin inside [f_min, f_max]")
    return idx


def _fft_unpadded_lags(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    k: int,
    lags: tuple[int, int],
    stages: Stages,
    mem_budget_mb: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """With lags: unpadded spectra of the K-block sums for every lag; only the in-band bins are stored."""
    m = ref.shape[0]
    n = m // k
    if n < 2:
        raise ValueError("K too large for the signal length")
    f = coarse_freqs(n, grid.fs / k)
    band = _inband(f, grid)
    lo, hi = lags
    out = np.empty((hi - lo + 1, band.size), dtype=np.complex128)
    step = lags_per_chunk(m, mem_budget_mb)
    for c0 in range(lo, hi + 1, step):
        c1 = min(hi, c0 + step - 1)
        with stages("pre"):
            p = lag_products(ref, rx, (c0, c1))
            r = p[:, : n * k].reshape(c1 - c0 + 1, n, k).sum(axis=2)
        with stages("fft"):
            spec = scipy.fft.fft(r, axis=1)
        with stages("post"):
            out[c0 - lo : c1 - lo + 1] = spec[:, band]
    return out, f[band], n


@register(
    "fft-unpadded",
    "FFT without zero padding, K-block summation of the product",
    lag_search=True,
)
def fft_unpadded(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    *,
    stages: Stages,
    k: int = 1,
    lags: tuple[int, int] | None = None,
    mem_budget_mb: float = 256.0,
) -> Result:
    """Peak of the FFT of the product without zero padding (coarse: bins fs/N wide).

    Run through ``cafest.estimate("fft-unpadded", ref, rx, grid, ...)``. The product rx * conj(ref) is summed over
    blocks of `k` samples, then transformed; the result is the strongest in-band bin.

    Parameters
    ----------
    k : int, optional
        Block-sum length; k = 1 sums nothing. Default: 1.
    lags : tuple of int, optional
        Lag window (lo, hi); see `cafest.estimate`. Default: None.
    mem_budget_mb : float, optional
        Memory budget for the intermediate arrays, MB. Default: 256.0.

    Returns
    -------
    Result
        `caf`: the in-band spectrum, shape (n_bins,), or (n_lags, n_bins) with `lags`.
        diagnostics: bin_hz, freqs, K.

    Examples
    --------
    >>> cafest.estimate("fft-unpadded", ref, rx, grid, k=4).f_hat
    """
    k = int(k)
    if lags is not None:
        caf, fb, n = _fft_unpadded_lags(ref, rx, grid, k, lags, stages, mem_budget_mb)
        with stages("post"):
            i, j = argmax_abs_2d(caf)
        return Result(float(fb[j]), lags[0] + i, {"bin_hz": grid.fs / (k * n), "freqs": fb, "K": k}, caf)
    spec, f = fft_unpadded_spectrum(ref, rx, grid.fs, k, stages)
    with stages("post"):
        inband = _inband(f, grid)
        j = inband[int(np.argmax(np.abs(spec[inband])))]
    return Result(
        float(f[j]), None, {"bin_hz": grid.fs / (k * spec.shape[0]), "freqs": f[inband], "K": k}, spec[inband]
    )

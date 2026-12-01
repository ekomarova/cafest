"""Frequency grids. Convention: both ends included, f_k = f_min + k*df, k = 0..M-1."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.fft


@dataclass(frozen=True)
class GridSpec:
    """Frequencies to search, in Hz, both ends included: f_k = f_min + k*df.

    `fs` is the sampling rate of the signals passed to `cafest.estimate` (the only place it is given), `f_min` and
    `f_max` bound the search band, `df` is the step between grid points.

    Raises ValueError on construction if a number is not finite, if `fs` or `df` is not positive, or if
    f_min > f_max (f_min == f_max is a grid of one point). Whether (f_max - f_min)/df and fs/df are integers is not
    checked here: only some methods need it, and they check it themselves.
    """

    fs: float
    f_min: float
    f_max: float
    df: float

    def __post_init__(self) -> None:
        """Reject values that no method can use, so that every method fails the same way on them."""
        for name in ("fs", "f_min", "f_max", "df"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"GridSpec.{name} must be finite, got {value}")
        if self.fs <= 0.0:
            raise ValueError(f"GridSpec.fs must be > 0, got {self.fs}")
        if self.df <= 0.0:
            raise ValueError(f"GridSpec.df must be > 0, got {self.df}")
        if self.f_min > self.f_max:
            raise ValueError(f"GridSpec.f_min must be <= f_max, got f_min={self.f_min}, f_max={self.f_max}")

    @property
    def n_points(self) -> int:
        """Number of grid points; (f_max - f_min)/df must be an integer."""
        m = (self.f_max - self.f_min) / self.df
        r = round(m)
        if abs(m - r) > 1e-9:
            raise ValueError(f"(f_max - f_min)/df = {m} is not an integer")
        return int(r) + 1

    def freqs(self) -> np.ndarray:
        """Grid frequencies in Hz, ascending."""
        return self.f_min + self.df * np.arange(self.n_points)

    @property
    def nfft(self) -> int:
        """FFT length whose bin spacing is exactly df: fs/df (must be an integer)."""
        n = self.fs / self.df
        r = round(n)
        if abs(n - r) > 1e-9:
            raise ValueError(f"fs/df = {n} is not an integer; zero padding cannot hit the grid")
        return int(r)

    def bin_indices(self) -> np.ndarray:
        """Indices into an nfft-point FFT (negative frequencies wrap) for every grid frequency."""
        q = self.f_min / self.df
        if abs(q - round(q)) > 1e-9:
            raise ValueError(
                f"f_min must be a multiple of df for FFT-based methods, got f_min={self.f_min}, df={self.df}"
            )
        return (int(round(q)) + np.arange(self.n_points)) % self.nfft


def coarse_freqs(n: int, fs: float) -> np.ndarray:
    """Frequency axis of an n-point FFT (bins at k*fs/n, negative frequencies in the upper half)."""
    return scipy.fft.fftfreq(n, d=1.0 / fs)


def inband_indices(f: np.ndarray, grid: GridSpec) -> np.ndarray:
    """Indices of the coarse FFT bins `f` (Hz) inside [f_min, f_max], both ends included.

    Raises ValueError, naming the band and the bin spacing, when no bin falls inside (a band narrower than a bin).
    """
    idx = np.flatnonzero((f >= grid.f_min - 1e-9) & (f <= grid.f_max + 1e-9))
    if idx.size == 0:
        bin_hz = float(np.abs(f[1] - f[0])) if f.size > 1 else float("nan")
        raise ValueError(
            f"no FFT bin inside [f_min, f_max] = [{grid.f_min}, {grid.f_max}] Hz: the bins of the unpadded spectrum "
            f"are {bin_hz} Hz apart; widen the band or use a method with zero padding (fft-zeropad, czt)"
        )
    return idx

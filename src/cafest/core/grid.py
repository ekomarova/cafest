"""Frequency grids. Convention: both ends included, f_k = f_min + k*df, k = 0..M-1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import backend


@dataclass(frozen=True)
class GridSpec:
    """Frequency grid in Hz, both ends included: f_k = f_min + k*df, sampling rate fs."""

    fs: float
    f_min: float
    f_max: float
    df: float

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
            raise ValueError("f_min must be a multiple of df for FFT-based methods")
        return (int(round(q)) + np.arange(self.n_points)) % self.nfft


def coarse_freqs(n: int, fs: float) -> np.ndarray:
    """Frequency axis of an n-point FFT (bins at k*fs/n, negative frequencies in the upper half)."""
    return backend.fftfreq(n, d=1.0 / fs)

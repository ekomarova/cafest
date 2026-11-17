"""Single computational backend (NumPy/SciPy) shared by every method.

Numerical primitives (FFT, CZT, convolution, linear algebra, matrix product) with the same choices for every method:
  * FFT: scipy.fft with ``workers`` from the config. Lengths are rounded up with ``fast_len``, except lengths that
    define a frequency grid (fs/df), which are used exactly.
  * SVD: scipy.linalg.svd with lapack_driver="gesvd". Linear solve: scipy.linalg.solve (LU), no explicit inverses.
  * dtype complex128, C-contiguous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as _sfft
import scipy.linalg as _sla
import scipy.signal as _ssig
from numpy.typing import ArrayLike

DTYPE = np.complex128
SVD_DRIVER = "gesvd"
SOLVE_ASSUME_A = "gen"


@dataclass
class Config:
    """Backend settings; workers is the thread count of the FFT calls."""

    workers: int = 1


config = Config()


def configure(*, workers: int | None = None) -> None:
    """Set the FFT worker count; None leaves it unchanged.

    Only the FFT threads are set here. BLAS threads (Accelerate on macOS) are set through the environment variable
    VECLIB_MAXIMUM_THREADS before the process starts.
    """
    if workers is not None:
        config.workers = int(workers)


def as_c128(x: ArrayLike) -> np.ndarray:
    """Return x as C-contiguous complex128 without copying when it already is."""
    return np.ascontiguousarray(x, dtype=DTYPE)


def fast_len(n: int) -> int:
    """The single FFT length rule for lengths that are not fixed by a grid."""
    return int(_sfft.next_fast_len(int(n), real=False))


def fft(x: ArrayLike, n: int | None = None, axis: int = -1) -> np.ndarray:
    """Forward FFT along `axis` (zero-padded or cut to n points), complex128."""
    x = as_c128(x)
    return _sfft.fft(x, n=n, axis=axis, workers=config.workers)


def ifft(x: ArrayLike, n: int | None = None, axis: int = -1) -> np.ndarray:
    """Inverse FFT along `axis` (n points), complex128."""
    x = as_c128(x)
    return _sfft.ifft(x, n=n, axis=axis, workers=config.workers)


def czt(x: ArrayLike, m: int, w: complex, a: complex = 1.0 + 0.0j, axis: int = -1) -> np.ndarray:
    """Chirp z-transform: m points z_k = a * w**-k of x along `axis`."""
    return _ssig.czt(as_c128(x), m=m, w=w, a=a, axis=axis)


def oaconvolve(a: ArrayLike, b: ArrayLike, mode: str = "full", axes: int | tuple[int, ...] | None = None) -> np.ndarray:
    """Overlap-add convolution of a and b along `axes` (scipy.signal.oaconvolve)."""
    return _ssig.oaconvolve(as_c128(a), as_c128(b), mode=mode, axes=axes)


def svd(a: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full SVD (u, s, vh) with the fixed LAPACK driver."""
    return _sla.svd(as_c128(a), full_matrices=True, lapack_driver=SVD_DRIVER)


def eigh(a: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (ascending) and eigenvectors of a Hermitian matrix."""
    return _sla.eigh(as_c128(a))


def solve(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Solve a x = b by LU, without forming an inverse."""
    return _sla.solve(as_c128(a), as_c128(b), assume_a=SOLVE_ASSUME_A)


def matmul(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Matrix product of complex128 operands."""
    return as_c128(a) @ as_c128(b)


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """Frequency axis of an n-point FFT with sample spacing d (axis helper, not a transform)."""
    return _sfft.fftfreq(int(n), d=d)

"""Single computational backend (NumPy/SciPy) shared by every method.

This is the ONLY module that may call scipy.fft, scipy.signal.oaconvolve/czt,
numpy.linalg, scipy.linalg or the ``@`` operator (enforced by tools/checks/audit_backend.py).
Method code holds the algorithmic logic; the numerical primitives come from here, with
one fixed choice of function, dtype, worker count and FFT length rule.

Fixed choices:
  * FFT: scipy.fft, ``workers`` from the config, length rule ``fast_len`` (scipy next_fast_len);
    lengths that define a frequency grid (e.g. fs/df) are used exactly, never rounded.
  * SVD: scipy.linalg.svd, lapack_driver="gesvd".
  * Linear solve: scipy.linalg.solve, assume_a="gen" (LU), no explicit inverses.
  * dtype complex128, C-contiguous.
BLAS/LAPACK threads (Apple Accelerate) are controlled only by the VECLIB_MAXIMUM_THREADS
environment variable set before the process starts; threadpoolctl does not see Accelerate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass
class Counters:
    """Number of backend calls since the last reset (reported in the result diagnostics)."""

    fft_calls: int = 0
    fft_lengths: list = field(default_factory=list)  # (n, batch, direction)
    czt_calls: int = 0
    oaconv_calls: int = 0
    svd_calls: int = 0
    eigh_calls: int = 0
    solve_calls: int = 0
    matmul_calls: int = 0

    def snapshot(self) -> dict:
        """Plain-dict copy of the counters."""
        return {
            "fft_calls": self.fft_calls,
            "fft_lengths": list(self.fft_lengths),
            "czt_calls": self.czt_calls,
            "oaconv_calls": self.oaconv_calls,
            "svd_calls": self.svd_calls,
            "eigh_calls": self.eigh_calls,
            "solve_calls": self.solve_calls,
            "matmul_calls": self.matmul_calls,
        }


config = Config()
counters = Counters()


def configure(*, workers: int | None = None) -> None:
    """Set the FFT worker count; None leaves it unchanged.

    Only the FFT threads are set here. BLAS threads (Accelerate on macOS) are set through the environment variable
    VECLIB_MAXIMUM_THREADS before the process starts.
    """
    if workers is not None:
        config.workers = int(workers)


def reset_counters() -> None:
    """Start a new set of call counters."""
    global counters
    counters = Counters()


def as_c128(x: ArrayLike) -> np.ndarray:
    """Return x as C-contiguous complex128 without copying when it already is."""
    return np.ascontiguousarray(x, dtype=DTYPE)


def fast_len(n: int) -> int:
    """The single FFT length rule for lengths that are not fixed by a grid."""
    return int(_sfft.next_fast_len(int(n), real=False))


def fft(x: ArrayLike, n: int | None = None, axis: int = -1) -> np.ndarray:
    """Forward FFT along `axis` (zero-padded or cut to n points), complex128."""
    x = as_c128(x)
    nn = x.shape[axis] if n is None else n
    counters.fft_calls += 1
    counters.fft_lengths.append((nn, x.size // x.shape[axis], "fwd"))
    return _sfft.fft(x, n=n, axis=axis, workers=config.workers)


def ifft(x: ArrayLike, n: int | None = None, axis: int = -1) -> np.ndarray:
    """Inverse FFT along `axis` (n points), complex128."""
    x = as_c128(x)
    nn = x.shape[axis] if n is None else n
    counters.fft_calls += 1
    counters.fft_lengths.append((nn, x.size // x.shape[axis], "inv"))
    return _sfft.ifft(x, n=n, axis=axis, workers=config.workers)


def czt(x: ArrayLike, m: int, w: complex, a: complex = 1.0 + 0.0j, axis: int = -1) -> np.ndarray:
    """Chirp z-transform: m points z_k = a * w**-k of x along `axis`."""
    counters.czt_calls += 1
    return _ssig.czt(as_c128(x), m=m, w=w, a=a, axis=axis)


def oaconvolve(a: ArrayLike, b: ArrayLike, mode: str = "full", axes: int | tuple[int, ...] | None = None) -> np.ndarray:
    """Overlap-add convolution of a and b along `axes` (scipy.signal.oaconvolve)."""
    counters.oaconv_calls += 1
    return _ssig.oaconvolve(as_c128(a), as_c128(b), mode=mode, axes=axes)


def svd(a: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full SVD (u, s, vh) with the fixed LAPACK driver."""
    counters.svd_calls += 1
    return _sla.svd(as_c128(a), full_matrices=True, lapack_driver=SVD_DRIVER)


def eigh(a: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (ascending) and eigenvectors of a Hermitian matrix."""
    counters.eigh_calls += 1
    return _sla.eigh(as_c128(a))


def solve(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Solve a x = b by LU, without forming an inverse."""
    counters.solve_calls += 1
    return _sla.solve(as_c128(a), as_c128(b), assume_a=SOLVE_ASSUME_A)


def matmul(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Matrix product of complex128 operands."""
    counters.matmul_calls += 1
    return as_c128(a) @ as_c128(b)


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """Frequency axis of an n-point FFT with sample spacing d (axis helper, not a transform)."""
    return _sfft.fftfreq(int(n), d=d)


def scipy_version() -> str:
    """Version string of the installed SciPy."""
    import scipy

    return scipy.__version__

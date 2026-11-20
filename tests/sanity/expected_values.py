"""Expected values and tolerances for the sanity tests, computed from definitions, formulas and independent code."""

from __future__ import annotations

import numpy as np
from scipy import integrate, stats
from scipy.stats import norm
from spectrum import arburg

from reference.capon_burg_ref import capon_burg_ref

EPS = float(np.finfo(np.float64).eps)

# Chosen by convention: how often a correct method may fail a statistical check by chance.
RANDOM_FAIL_PROB = 1e-3
# The same level as a tolerance: standard errors allowed by one check (two-sided).
SIGMA_LIMIT = float(norm.isf(RANDOM_FAIL_PROB / 2.0))

# Settings of the refining methods (hierarchical, capon-*, music): the package defaults, passed explicitly.
REFINE_STEP_HZ = 0.01  # step of the fine grid, Hz (far below the tone bound, so rounding to it adds little)
REFINE_HALFWIDTH_HZ = 50.0  # half-width of the fine window, Hz


# ---------------------------------------------------------------- rounding
def sum_error(n: int, scale: float = 1.0) -> float:
    """Worst-case rounding error of a sum of n terms of size at most `scale` (Higham: gamma_n ~ n eps)."""
    return n * EPS * scale


def flop_error(ops: int) -> float:
    """Relative rounding error of a formula with `ops` elementary operations."""
    return ops * EPS


def fft_error(n_terms: int, n_out: int, norm_x: float, norm_h: float) -> float:
    """Absolute rounding error of a CAF value computed with FFTs.

    Leading-order bound for an FFT convolution of length L: eps log2(L) ||x||_2 ||h||_2.
    """
    length = n_terms + n_out
    return EPS * float(np.log2(length)) * norm_x * norm_h


def czt_error(n_terms: int, n_out: int, scale: float) -> float:
    """Absolute rounding error of a CZT value of size `scale` (scipy.signal.czt).

    The chirp w ** (k^2 / 2), k up to n_terms + n_out, has |w| = 1 only to eps/2, so its modulus drifts by up to
    (k^2 / 2) eps: a relative error of that size on every value.
    """
    return ((n_terms + n_out) ** 2 / 2.0) * EPS * scale


def node_tol_hz(n: int, bin_hz: float, f_max: float) -> float:
    """Tolerance for a frequency that must be a node: node arithmetic plus the interpolation offset of an exact tone."""
    return EPS * f_max + sum_error(n, bin_hz)


def peak_bins(x: np.ndarray) -> tuple[int, complex, complex, complex]:
    """Index k of the largest DFT bin of x (np.fft.fft) and the bins k - 1, k, k + 1."""
    s = np.fft.fft(x)
    k = int(np.argmax(np.abs(s)))
    return k, s[k - 1], s[k], s[(k + 1) % s.size]


def three_bin_offsets(rm: complex, r0: complex, rp: complex, n: int) -> dict[str, float]:
    """Offset (in bins) from the centre bin by the textbook formulas: parabola, Jacobsen, Candan, log-parabola."""
    jac = float(((rm - rp) / (2 * r0 - rm - rp)).real)
    ym, y0, yp = abs(rm), abs(r0), abs(rp)
    # an exact-node tone has zero neighbours: the log-parabola is undefined there (nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lm, l0, lp = np.log([ym, y0, yp])
        logpar = float(0.5 * (lm - lp) / (lm - 2 * l0 + lp))
    return {
        "parabolic-interp": float(0.5 * (ym - yp) / (ym - 2 * y0 + yp)),
        "three-bin-jacobsen": jac,
        "three-bin-candan": float(np.tan(np.pi / n) / (np.pi / n) * jac),
        "three-bin-logparabola": logpar,
    }


def offset_error_bounds(rm: complex, r0: complex, rp: complex, n: int) -> dict[str, float]:
    """First-order effect of rounding on `three_bin_offsets`, in bins.

    Each bin is a sum of n unit terms (error at most n * n * eps). The bound adds up the change of the offset when
    each of the six real components moves by that amount.
    """
    base = three_bin_offsets(rm, r0, rp, n)
    eta = sum_error(n, n)
    out = dict.fromkeys(base, 0.0)
    for idx in range(3):
        for step in (eta, 1j * eta):
            bins = [rm, r0, rp]
            bins[idx] = bins[idx] + step
            moved = three_bin_offsets(*bins, n)
            for key in out:
                out[key] += abs(moved[key] - base[key])
    return out


# ---------------------------------------------------------------- statistics
def quantised_noise_moments(sigma: float, step: float) -> tuple[float, float]:
    """Second and fourth moment of e = n - r: n ~ N(0, sigma^2), r uniform on (-step/2, step/2), independent.

    This is the error of an estimator that returns the nearest grid node when the shift is uniform over many cells.
    """
    q2 = step**2 / 12.0
    q4 = step**4 / 80.0
    return sigma**2 + q2, 3 * sigma**4 + 6 * sigma**2 * q2 + q4


def rmse_rel_se(m2: float, m4: float, r: int) -> float:
    """Relative standard error of an RMSE of r errors with moments m2 and m4 (delta method)."""
    return float(np.sqrt((m4 - m2**2) / r) / (2.0 * m2))


def rmse_interval(m2: float, m4: float, r: int) -> tuple[float, float]:
    """Interval that the RMSE of r errors falls into with probability 1 - RANDOM_FAIL_PROB."""
    h = SIGMA_LIMIT * rmse_rel_se(m2, m4, r)
    return float(np.sqrt(m2) * (1 - h)), float(np.sqrt(m2) * (1 + h))


def outlier_probability(snr_db: float, n: int, n_bins: float) -> float:
    """Probability that the periodogram peak of a tone in white noise is not the signal bin.

    The signal bin is Rice distributed, each of the other n_bins - 1 bins Rayleigh (noise scale 1):
    P(correct) = integral of rice.pdf(y) (1 - exp(-y^2 / 2))^(n_bins - 1) dy.
    """
    b = float(np.sqrt(2 * n * 10 ** (snr_db / 10)))
    correct, _ = integrate.quad(
        lambda y: stats.rice.pdf(y, b) * (1 - np.exp(-(y**2) / 2)) ** (n_bins - 1), 0.0, b + 12.0, limit=200
    )
    # quad rounding can leave the value just outside [0, 1]
    return float(min(max(1.0 - correct, 0.0), 1.0))


def mean_bound(e: np.ndarray) -> float:
    """Largest |mean| consistent with zero mean: SIGMA_LIMIT standard errors of the mean."""
    return SIGMA_LIMIT * float(np.std(e, ddof=1)) / np.sqrt(e.size)


# ---------------------------------------------------------------- independent pseudo-spectra
def _toeplitz(r: np.ndarray) -> np.ndarray:
    p = r.size
    d = np.arange(p)[:, None] - np.arange(p)[None, :]
    return np.where(d >= 0, r[np.abs(d)], np.conj(r[np.abs(d)]))


def acm(x: np.ndarray, p: int) -> np.ndarray:
    """Biased sample autocorrelation matrix: r[l] = (1/N) sum_n x[n+l] conj(x[n]), by plain loops."""
    n = x.size
    r = np.array([np.sum(x[lag:] * np.conj(x[: n - lag])) / n for lag in range(p)])
    return _toeplitz(r)


def _steering(freqs: np.ndarray, p: int, fs: float) -> np.ndarray:
    return np.exp(2j * np.pi * np.outer(np.arange(p), freqs) / fs)


def capon_sample_spectrum(x: np.ndarray, p: int, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Capon P(f) = 1 / (e^H R^-1 e) with the sample matrix and an explicit inverse."""
    rinv = np.linalg.inv(acm(x, p))
    e = _steering(freqs, p, fs)
    return 1.0 / np.real(np.einsum("if,ij,jf->f", np.conj(e), rinv, e))


def music_spectrum(x: np.ndarray, p: int, nsig: int, freqs: np.ndarray, fs: float) -> np.ndarray:
    """MUSIC 1 / sum |e^H v|^2 over the p - nsig eigenvectors of the smallest eigenvalues."""
    _, v = np.linalg.eigh(acm(x, p))
    e = _steering(freqs, p, fs)
    return 1.0 / np.sum(np.abs(np.conj(e).T @ v[:, : p - nsig]) ** 2, axis=1)


def _ar_covariance(a: np.ndarray, sigma2: float) -> np.ndarray:
    """Covariance T[i, j] = r[i - j] of the AR process with error filter a (a[0] = 1) and innovation power sigma2.

    The correlations solve the Yule-Walker equations sum_k a_k r[l - k] = sigma2 delta_l, linear in (r0, Re r, Im r).
    """
    m = a.size - 1

    def r_of(u: np.ndarray) -> np.ndarray:
        return np.concatenate([[u[0]], u[1 : m + 1] + 1j * u[m + 1 :]])

    def resid(u: np.ndarray) -> np.ndarray:
        r = r_of(u)
        out = []
        for lag in range(m + 1):
            t = sum(a[k] * (r[lag - k] if lag - k >= 0 else np.conj(r[k - lag])) for k in range(m + 1))
            out += [t.real - (sigma2 if lag == 0 else 0.0), t.imag]
        return np.array(out)

    b = -resid(np.zeros(2 * m + 1))
    cols = [resid(e) + b for e in np.eye(2 * m + 1)]
    u, *_ = np.linalg.lstsq(np.stack(cols, axis=1), b, rcond=None)
    return _toeplitz(r_of(u))


def capon_burg_spectrum(x: np.ndarray, p: int, freqs: np.ndarray, fs: float) -> np.ndarray:
    """Capon spectrum 1 / (e^H T^-1 e) of the covariance implied by a Burg AR fit (Spectrum library).

    For signals with noise only: on a noise-free tone Spectrum's error power is rounding noise and arburg raises a
    ValueError for more than half of the signals (see capon_burg_spectrum_noise_free).
    """
    a_tail, sigma2, _ = arburg(x, p - 1)
    t = _ar_covariance(np.concatenate([[1.0 + 0j], a_tail]), float(sigma2))
    e = _steering(freqs, p, fs)
    return 1.0 / np.real(np.einsum("if,ij,jf->f", np.conj(e), np.linalg.inv(t), e))


def capon_burg_spectrum_noise_free(x: np.ndarray, p: int, freqs: np.ndarray, fs: float, ridge: float) -> np.ndarray:
    """The same spectrum with the ridge of the package, from reference/capon_burg_ref.py (explicit sample loops,
    Yule-Walker covariance, matrix inverse); it is checked against Spectrum's arburg on noisy signals."""
    return capon_burg_ref(x, p, freqs, fs, ridge=ridge)


def music_rounding_bound(x: np.ndarray, p: int, nsig: int, freqs: np.ndarray, fs: float) -> float:
    """Bound on the difference of two computations of the normalised MUSIC pseudo-spectrum.

    First order: the noise eigenvectors move by (eps lambda_max + rounding of the autocorrelation sums) / gap, where
    gap separates signal from noise eigenvalues. The spectrum is 1 / S, S the projection of the steering vector on the
    noise subspace, so the relative error is 2 sqrt(p) (eigenvector error) / sqrt(S), worst at the peak.
    """
    n = x.size
    w, v = np.linalg.eigh(acm(x, p))
    gap = w[p - nsig] - w[p - nsig - 1]
    dv = (EPS * w[-1] + p * sum_error(n, n) / n) / gap
    proj = np.sum(np.abs(np.conj(_steering(freqs, p, fs)).T @ v[:, : p - nsig]) ** 2, axis=1)
    return float(2 * np.sqrt(p) * dv / np.sqrt(proj.min()))


def fine_nodes(diagnostics: dict, step: float = REFINE_STEP_HZ) -> np.ndarray:
    """Fine-grid nodes of a refining method: the coarse peak +- (n_fine // 2) steps."""
    half = diagnostics["n_fine"] // 2
    return diagnostics["coarse_hz"] + step * np.arange(-half, half + 1)


def pseudo_spectrum_peak(
    name: str, x: np.ndarray, order: int, nodes: np.ndarray, fs: float, burg_ridge: float | None = None
) -> float:
    """Peak of the independent pseudo-spectrum of method `name` on `nodes` (one tone).

    capon-burg: with `burg_ridge` None the signal must have noise and Spectrum's Burg fit is used; otherwise the
    noise-free reference with that ridge.
    """
    if name == "capon-sample":
        s = capon_sample_spectrum(x, order, nodes, fs)
    elif name == "capon-burg":
        if burg_ridge is None:
            s = capon_burg_spectrum(x, order, nodes, fs)
        else:
            s = capon_burg_spectrum_noise_free(x, order, nodes, fs, burg_ridge)
    elif name == "music":
        s = music_spectrum(x, order, 1, nodes, fs)
    else:
        raise ValueError(f"no independent pseudo-spectrum for method {name!r}")
    return float(nodes[int(np.argmax(s))])

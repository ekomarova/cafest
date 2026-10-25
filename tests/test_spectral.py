"""Capon (capon-burg) and MUSIC (music) numerics against the independent Spectrum library [13] and analytic controls.

Spectrum is a dev extra (pip install cafest[validation]); tools/experiments/compare_with_spectrum.py prints the full comparison table
(its output goes to docs/logs/). The two formulations differ in the points listed in the comments of the tests below.
"""

import numpy as np
import pytest

from cafest.methods import spectral as sp

spectrum = pytest.importorskip("spectrum")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
import compare_with_spectrum as g8  # noqa: E402

P = 16
CASES = [(256, (0.1234,), 5.0), (256, (0.1234,), 20.0), (512, (0.1234,), 20.0), (512, (0.1234,), 40.0),
         (512, (0.10, 0.22), 20.0), (512, (0.10, 0.22), 40.0)]


@pytest.mark.parametrize("n,fr,snr", CASES)
def test_music_same_covariance_identical_to_spectrum_for_both_drivers(n, fr, snr):
    x = g8.tones(n, fr, snr, seed=n + int(snr))
    f, ps = g8.spectrum_music(x, P, len(fr))
    r_fb = g8.fb_covariance(x, P)
    for drv in ("svd", "eigh"):
        nz, _, m = sp.noise_subspace(r_fb, nsig=len(fr), driver=drv)
        ours = sp.music_pseudospectrum(nz, f, 1.0)
        assert m == len(fr)
        assert g8.corr(ours, ps) > 1 - 1e-9                                  # same shape (also fixes the sign of the frequency axis)
        assert g8.peaks(f, ours, len(fr)) == g8.peaks(f, ps, len(fr))


@pytest.mark.parametrize("n,fr,snr", CASES)
def test_capon_burg_form_identical_to_spectrum_minvar(n, fr, snr):
    x = g8.tones(n, fr, snr, seed=n + int(snr))
    f, pm = g8.spectrum_minvar(x, P)
    a, perr = sp.burg(x, P - 1)
    from spectrum import arburg

    a_ref, p_ref, _ = arburg(x, P - 1)
    np.testing.assert_allclose(a[1:], a_ref, rtol=1e-9, atol=1e-9)           # our Burg = Spectrum's
    assert perr == pytest.approx(p_ref, rel=1e-9)
    np.testing.assert_allclose(sp.capon_from_burg(a, perr, f, 1.0), pm, rtol=1e-8)


@pytest.mark.parametrize("n,fr,snr", [c for c in CASES if c[2] >= 20.0])
def test_end_to_end_peak_positions_agree_with_spectrum(n, fr, snr):
    """Each package uses its own correlation matrix estimate (ours: biased forward autocorrelation; Spectrum MUSIC:
    forward-backward data matrix, Spectrum Capon: Burg AR), so only the peak positions are compared (< 0.05 bin of 1/N
    for MUSIC at SNR >= 20 dB; the shape correlation is reported by tools/experiments/compare_with_spectrum.py, not asserted)."""
    x = g8.tones(n, fr, snr, seed=n + int(snr))
    f, ps = g8.spectrum_music(x, P, len(fr))
    r = sp.toeplitz_hermitian(sp.acm_sample(x, P))
    nz, _, _ = sp.noise_subspace(r, nsig=len(fr))
    mus = sp.music_pseudospectrum(nz, f, 1.0)
    d = np.max(np.abs(np.array(g8.peaks(f, mus, len(fr))) - np.array(g8.peaks(f, ps, len(fr))))) * n
    assert d < 0.05
    fm, pm = g8.spectrum_minvar(x, P)
    cap = sp.capon_pseudospectrum(r, fm, 1.0)
    dc = np.max(np.abs(np.array(g8.peaks(fm, cap, len(fr))) - np.array(g8.peaks(fm, pm, len(fr))))) * n
    assert dc < 0.15                                                         # different correlation estimates: looser


def test_spectrum_music_axis_quirk_is_documented():
    """Spectrum 0.10.0 [13]: the non-negative half of the MUSIC output axis is shifted by one bin (DC missing)."""
    n = np.arange(512)
    x = np.exp(2j * np.pi * 0.25 * n) + 1e-3 * np.random.default_rng(1).standard_normal(512)
    from spectrum import music

    psd, _ = music(x, P, NSIG=1, NFFT=4096)
    i = int(np.argmax(psd))
    assert i == 3071 and i / 4096 - 0.5 != pytest.approx(0.25)               # naive axis reads 0.249756, effective axis 0.25


# ----------------------------------------------------------------- analytic controls (no library involved)
def _peak_error_bins(kind, snr_db, n=512, f0=0.1234, seed=0):
    x = g8.tones(n, (f0,), snr_db, seed)
    r = sp.toeplitz_hermitian(sp.acm_sample(x, P))
    grid = f0 + np.linspace(-0.5, 0.5, 2001) / n                            # +-0.5 bin around the truth
    if kind == "music":
        nz, _, _ = sp.noise_subspace(r, nsig=1)
        s = sp.music_pseudospectrum(nz, grid, 1.0)
    else:
        s = sp.capon_pseudospectrum(r, grid, 1.0)
    return (grid[int(np.argmax(s))] - f0) * n


@pytest.mark.parametrize("n,fr,snr", CASES)
def test_capon_sample_form_equals_an_independent_direct_computation(n, fr, snr):
    """Capon from the biased sample autocorrelation matrix (capon-sample), written from the definition with plain loops,
    an explicit inverse per frequency and no FFT: r[l] = (1/N) sum_n x[n+l] conj(x[n]), R[i, j] = r[i - j], P(f) = 1 / (e^H R^-1 e)."""
    x = g8.tones(n, fr, snr, seed=n + int(snr))
    r = np.array([np.sum(x[l:] * np.conj(x[:n - l])) / n for l in range(P)])
    R = np.array([[r[i - j] if i >= j else np.conj(r[j - i]) for j in range(P)] for i in range(P)])
    freqs = fr[0] + np.linspace(-2.0, 2.0, 41) / n                           # a few bins around the first tone
    p_direct = np.empty(freqs.shape[0])
    for m, f in enumerate(freqs):
        e = np.exp(2j * np.pi * f * np.arange(P))
        p_direct[m] = 1.0 / np.real(np.conj(e) @ np.linalg.inv(R) @ e)
    R_package = sp.toeplitz_hermitian(sp.acm_sample(x, P))
    np.testing.assert_allclose(R_package, R, rtol=1e-10, atol=1e-12)
    p_package = sp.capon_pseudospectrum(R_package, freqs, 1.0)
    np.testing.assert_allclose(p_package, p_direct, rtol=1e-7)


@pytest.mark.parametrize("kind", ["music", "capon"])
def test_noiseless_limit_peak_on_the_tone(kind):
    assert abs(_peak_error_bins(kind, 100.0)) < 2e-3


@pytest.mark.parametrize("kind", ["music", "capon"])
def test_error_decreases_with_snr(kind):
    rmse = [np.sqrt(np.mean([_peak_error_bins(kind, snr, seed=s) ** 2 for s in range(40)])) for snr in (0.0, 10.0, 20.0, 30.0)]
    assert all(b < 1.1 * a for a, b in zip(rmse, rmse[1:])) and rmse[-1] < 0.3 * rmse[0]


def test_svd_and_eigh_give_the_same_noise_projector():
    x = g8.tones(512, (0.1, 0.22), 30.0, seed=3)
    r = sp.toeplitz_hermitian(sp.acm_sample(x, P))
    n1, s1, _ = sp.noise_subspace(r, nsig=2, driver="svd")
    n2, s2, _ = sp.noise_subspace(r, nsig=2, driver="eigh")
    np.testing.assert_allclose(s1, s2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(n1 @ n1.conj().T, n2 @ n2.conj().T, atol=1e-10)


def test_threshold_rule_f59_signal_dimension():
    s = np.array([100.0, 80.0, 1.0, 1.0, 1.0, 1.0])
    assert sp.signal_dimension(s, 0.3) == 2 and sp.signal_dimension(s, 0.9) == 1 and sp.signal_dimension(s, 0.0) == 6

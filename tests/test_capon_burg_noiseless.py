"""capon-burg against the Spectrum library across signals and noise levels, and on noise-free tones.

The plain Burg fit equals Spectrum's wherever Spectrum returns a result; when the plain fit breaks down (a noise-free
tone: prediction-error power 0 or rounding noise), a small ridge keeps the spectrum defined.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from spectrum import arburg, minvar

import cafest
from cafest import GridSpec
from cafest import pseudospectra as sp
from cafest.signals import SignalSpec, generate
from reference.capon_burg_ref import burg_loops, capon_burg_ref

FS = 600e3
EPS = float(np.finfo(np.float64).eps)
NFFT = 8192  # cycles/sample grid shared with Spectrum (fs = 1)
# Difference between capon-burg and Spectrum's minvar relative to eps * p^2 * (signal power / prediction-error power),
# the size of the rounding error of the formula. Measured over tone, two tones and MSK, SNR 0..90 dB, p = 8, 24,
# N = 128, 512, 10 seeds each: at most 2.4 (below 1 for one tone and MSK). The tests allow 5 times the scale.
ROUNDING_ALLOWED = 5.0


def tone(freq_hz: float, n: int = 600, amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.exp(2j * np.pi * freq_hz * np.arange(n) / FS)


def signal(kind: str, n: int, snr_db: float | None, seed: int) -> tuple[np.ndarray, float]:
    """(x, tone frequency in cycles/sample); x is what capon-burg sees: a tone, two tones 3 bins apart (the first
    frequency is returned) or the product rx * conj(ref) of a noisy MSK pair."""
    rng = np.random.default_rng(np.random.SeedSequence([20261120, n, seed]))
    t = np.arange(n)
    if kind == "msk":
        shift = float(rng.uniform(-3000.0, 3000.0))
        pair = generate(SignalSpec(n=n, shift=shift, snr_db=snr_db), seed=seed)
        return pair.rx * np.conj(pair.ref), shift / FS
    f0 = float(rng.uniform(-0.3, 0.3))
    freqs = (f0,) if kind == "tone" else (f0, f0 + 3.0 / n)
    x = sum(np.exp(2j * np.pi * (f * t + rng.uniform(0.0, 1.0))) for f in freqs)
    if snr_db is not None:
        var = 10 ** (-snr_db / 10)
        x = x + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(var / 2)
    return x, f0


# ---------------------------------------------------------------- against the Spectrum library
@pytest.mark.parametrize("kind", ["tone", "two_tones", "msk"])
@pytest.mark.parametrize("snr_db", [0.0, 20.0, 40.0, 60.0, 80.0, 90.0])
def test_capon_burg_equals_spectrum_minvar_while_the_plain_fit_works(kind, snr_db):
    freqs = np.fft.fftfreq(NFFT)
    for n in (128, 512):
        for p in (8, 24):
            x, _ = signal(kind, n, snr_db, seed=p)
            lib, _, _ = minvar(x, p, NFFT=NFFT)
            ours = sp.capon_burg_pseudospectrum(x, p, freqs, 1.0)
            _, p_err = sp.burg(x, p - 1)
            bound = ROUNDING_ALLOWED * EPS * p**2 * np.mean(np.abs(x) ** 2) / p_err
            top = lib >= 1e-3 * lib.max()  # the part of the spectrum within 30 dB of its peak
            assert np.max(np.abs(ours[top] / lib[top] - 1.0)) <= bound, (kind, snr_db, n, p)
            cells = abs(int(np.argmax(ours)) - int(np.argmax(lib)))
            assert min(cells, NFFT - cells) <= 1, (kind, snr_db, n, p)


@pytest.mark.parametrize("snr_db", [10.0, 20.0, 40.0])
def test_burg_loops_reference_equals_spectrum_on_noisy_signals(snr_db):
    """Ties the slow reference to the independent library where the library works (signals with noise)."""
    x = generate(SignalSpec(n=300, shift=1234.4, snr_db=snr_db), seed=7).rx
    a_ref, p_ref = burg_loops(x, 15, ridge=0.0)
    a_lib, p_lib, _ = arburg(x, 15)
    np.testing.assert_allclose(a_ref[1:], a_lib, rtol=1e-9, atol=1e-9)
    assert p_ref == pytest.approx(p_lib, rel=1e-9)


def test_spectrum_breaks_down_on_noise_free_tones_where_capon_burg_does_not():
    """Records the limit shared with the library: a noise-free tone gives a ValueError in Spectrum's arburg for many
    signals; capon-burg returns a finite positive spectrum with its peak at the tone for all of them."""
    failures = total = 0
    for n in (64, 200, 512):
        for p in (2, 5, 16, 30):
            for i in range(8):
                x, f0 = signal("tone", n, None, seed=100 * p + i)
                total += 1
                try:
                    arburg(x, p - 1)
                except ValueError:
                    failures += 1
                step = 0.5 / n / 100
                freqs = f0 + (np.arange(-100, 101) + 0.37) * step  # the tone is between two nodes
                with warnings.catch_warnings(), np.errstate(all="raise"):
                    warnings.simplefilter("error")
                    pk = sp.capon_burg_pseudospectrum(x, p, freqs, 1.0)
                assert np.all(np.isfinite(pk)) and np.all(pk > 0.0), (n, p, i)
                assert abs(freqs[int(np.argmax(pk))] - f0) <= step, (n, p, i)
    assert failures > 0, f"expected Spectrum to fail on some of {total} noise-free tones"


# ---------------------------------------------------------------- noise-free tones, the fallback ridge
@pytest.mark.parametrize("order", [2, 5, 50, 200])
@pytest.mark.parametrize("freq_hz", [1234.4, 77.7, -2500.3])
def test_pure_tone_with_the_fallback_ridge_has_its_peak_on_the_tone_with_the_tone_power(order, freq_hz):
    amplitude = 1.7
    x = tone(freq_hz, amplitude=amplitude)
    freqs = freq_hz + np.arange(-3000, 3001) * 0.1
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        a, p_err = sp.burg(x, order - 1, sp.BURG_FALLBACK_RIDGE)
        pk = sp.capon_from_burg(a, p_err, freqs, FS)
    assert p_err > 0.0
    assert np.all(np.isfinite(pk)) and np.all(pk > 0.0)
    assert freqs[int(np.argmax(pk))] == pytest.approx(freq_hz, abs=1e-6)
    # The Capon spectrum at a tone's frequency is the tone's power.
    assert pk.max() == pytest.approx(np.mean(np.abs(x) ** 2), rel=1e-2)


def test_the_plain_fit_is_used_when_it_works():
    """No ridge is applied to a noisy signal: capon_burg_pseudospectrum equals the plain Burg spectrum."""
    x = generate(SignalSpec(n=400, shift=900.0, snr_db=30.0), seed=3).rx
    freqs = 900.0 + np.arange(-300, 301) * 0.1
    a, p_err = sp.burg(x, 19)
    np.testing.assert_array_equal(
        sp.capon_burg_pseudospectrum(x, 20, freqs, FS), sp.capon_from_burg(a, p_err, freqs, FS)
    )


def test_the_fallback_ridge_is_used_when_the_plain_fit_has_no_error_power():
    """Pure tone whose plain Burg fit is checked to be degenerate (error power not positive or spectrum not usable)."""
    degenerate = 0
    for n in (64, 200, 512):
        for p in (5, 16, 30):
            for i in range(10):
                x, f0 = signal("tone", n, None, seed=7 * p + i)
                freqs = f0 + (np.arange(-50, 51) + 0.37) * (0.5 / n / 50)
                with np.errstate(all="ignore"):
                    a, p_err = sp.burg(x, p - 1)
                    plain_ok = p_err > 0.0 and np.all(np.isfinite(pk := sp.capon_from_burg(a, p_err, freqs, 1.0)))
                    plain_ok = plain_ok and np.all(pk > 0.0)
                if plain_ok:
                    continue
                degenerate += 1
                a_r, p_r = sp.burg(x, p - 1, sp.BURG_FALLBACK_RIDGE)
                np.testing.assert_array_equal(
                    sp.capon_burg_pseudospectrum(x, p, freqs, 1.0), sp.capon_from_burg(a_r, p_r, freqs, 1.0)
                )
    assert degenerate > 0, "expected the plain fit to break down on some noise-free tones"


# ---------------------------------------------------------------- slow references (no Spectrum involved)
def test_burg_loops_reference_matches_the_package_with_and_without_noise():
    rng = np.random.default_rng(np.random.SeedSequence(5))
    noisy = tone(1234.4, 200) + 0.1 * (rng.standard_normal(200) + 1j * rng.standard_normal(200))
    # Without the ridge a noise-free tone is left with pure rounding noise after the first stage, so the two
    # implementations are only comparable there with the ridge.
    for x, ridge in ((noisy, 0.0), (noisy, sp.BURG_FALLBACK_RIDGE), (tone(1234.4, 200), sp.BURG_FALLBACK_RIDGE)):
        a, p_err = sp.burg(x, 7, ridge)
        a_ref, p_ref = burg_loops(x, 7, ridge)
        np.testing.assert_allclose(a, a_ref, rtol=1e-9, atol=1e-9)
        # p_err is a product of 1 - |k|^2: a rounding error of order eps in k becomes eps / p_err in a tiny result.
        rel = 1e-9 + 100 * EPS / p_ref
        assert p_err == pytest.approx(p_ref, rel=rel)


@pytest.mark.parametrize("snr_db", [10.0, 40.0, None])
def test_capon_from_burg_equals_the_explicit_inverse_of_the_implied_covariance(snr_db):
    n, order = 300, 6
    x = generate(SignalSpec(n=n, shift=1234.4, snr_db=snr_db), seed=11).rx
    freqs = 1234.4 + np.linspace(-800.0, 800.0, 41)
    ridge = 0.0 if snr_db is not None else sp.BURG_FALLBACK_RIDGE
    a, p_err = sp.burg(x, order - 1, ridge)
    got = sp.capon_from_burg(a, p_err, freqs, FS)
    exp = capon_burg_ref(x, order, freqs, FS, ridge=ridge)
    # The matrix of a noise-free tone is nearly singular (condition ~ 1 / ridge), which limits the agreement.
    np.testing.assert_allclose(got, exp, rtol=1e-3 if snr_db is None else 1e-8)


def test_negative_ridge_is_rejected():
    with pytest.raises(ValueError, match="-1.0"):
        sp.burg(tone(100.0), 3, ridge=-1.0)


@pytest.mark.parametrize("method", ["capon-burg", "capon-sample", "music"])
def test_estimate_recovers_the_shift_of_a_noise_free_signal_with_unknown_delay(method):
    m, delay, shift, step = 600, 12, 1234.4, 0.1
    ref = generate(SignalSpec(n=m), seed=2).ref_clean
    rx = np.zeros(delay + m + 20, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(rx.size) / FS)
    grid = GridSpec(FS, 0.0, 3000.0, 100.0)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        res = cafest.estimate(method, ref, rx, grid, lags=(0, 30), order=50, step_hz=step)
    assert res.tau_hat == delay
    assert res.f_hat == pytest.approx(shift, abs=step)

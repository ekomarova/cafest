"""FFT conventions: direct O(N^2) DFT, frequency sign, normalisation, frequency axes."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest.core import backend
from cafest.core.grid import GridSpec, coarse_freqs
from cafest.core.signals import SignalSpec, generate
from reference.direct import caf_direct, dft_direct, idft_direct

RNG = np.random.default_rng(np.random.SeedSequence(2))


def _rand(n):
    return RNG.standard_normal(n) + 1j * RNG.standard_normal(n)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 17, 64, 100])
def test_fft_matches_direct_dft(n):
    x = _rand(n)
    np.testing.assert_allclose(backend.fft(x), dft_direct(x), rtol=1e-12, atol=1e-12 * n)
    np.testing.assert_allclose(backend.ifft(x), idft_direct(x), rtol=1e-12, atol=1e-12)


def test_normalisation():
    n = 32
    x = _rand(n)
    assert abs(backend.fft(np.ones(n))[0] - n) < 1e-12  # forward unnormalised
    np.testing.assert_allclose(backend.ifft(backend.fft(x)), x, atol=1e-13)  # ifft carries 1/N
    spec = backend.fft(x)
    assert abs(np.sum(np.abs(x) ** 2) - np.sum(np.abs(spec) ** 2) / n) < 1e-10  # Parseval


def test_zero_padding_is_trailing_zeros():
    x = _rand(10)
    np.testing.assert_allclose(backend.fft(x, n=40), dft_direct(np.r_[x, np.zeros(30)]), atol=1e-11)


def test_batched_fft_along_axis():
    x = _rand(6 * 16).reshape(6, 16)
    np.testing.assert_allclose(backend.fft(x, axis=1), np.stack([dft_direct(r) for r in x]), atol=1e-11)
    np.testing.assert_allclose(backend.fft(x, axis=0), np.stack([dft_direct(c) for c in x.T]).T, atol=1e-11)


def test_frequency_axis():
    fs, n = 1000.0, 20
    f = coarse_freqs(n, fs)
    np.testing.assert_allclose(f, np.fft.fftfreq(n, 1 / fs))
    k0 = 3
    tone = np.exp(2j * np.pi * (k0 * fs / n) * np.arange(n) / fs)
    assert f[np.argmax(np.abs(backend.fft(tone)))] == pytest.approx(k0 * fs / n)
    tone = np.exp(-2j * np.pi * (k0 * fs / n) * np.arange(n) / fs)
    assert f[np.argmax(np.abs(backend.fft(tone)))] == pytest.approx(-k0 * fs / n)


def test_grid():
    g = GridSpec(fs=600e3, f_min=-5000.0, f_max=5000.0, df=1.0)
    assert g.n_points == 10001 and g.nfft == 600_000
    f = g.freqs()
    assert f[0] == -5000 and f[-1] == 5000
    idx = g.bin_indices()
    assert idx[0] == 600_000 - 5000 and idx[5000] == 0 and idx[-1] == 5000  # negative frequencies wrap
    with pytest.raises(ValueError):
        _ = GridSpec(fs=600e3, f_min=0, f_max=10, df=7.0).nfft
    with pytest.raises(ValueError):
        GridSpec(fs=600e3, f_min=0.5, f_max=10, df=1.0).bin_indices()


@pytest.mark.parametrize("shift", [3000.0, -3000.0, 1.0, -1.0, 0.0])
def test_fft_zeropad_sign_of_shift(shift):
    ref = np.exp(1j * 2 * np.pi * 0.01 * np.arange(500) ** 1.0 / 7)  # arbitrary unit-modulus signal
    n = np.arange(500)
    rx = ref * np.exp(2j * np.pi * shift * n / 600e3)
    g = GridSpec(fs=600e3, f_min=-5000.0, f_max=5000.0, df=1.0)
    r = cafest.estimate("fft-zeropad", ref, rx, g, keep_caf=True)
    assert r.f_hat == shift  # positive shift -> positive frequency, negative -> negative
    assert abs(r.caf[int(shift) + 5000]) == pytest.approx(500, rel=1e-12)  # unit-modulus: |A| = N at the tone


def test_fft_zeropad_caf_matches_direct_sum_on_small_n():
    p = generate(SignalSpec(n=64, snr_db=10.0, shift=1234.5, delay=0.3), seed=5)
    g = GridSpec(fs=600e3, f_min=-3000.0, f_max=3000.0, df=250.0)
    r = cafest.estimate("fft-zeropad", p.ref, p.rx, g, keep_caf=True)
    np.testing.assert_allclose(r.caf, caf_direct(p.ref, p.rx, g.freqs(), g.fs), rtol=1e-10, atol=1e-10)


def test_fft_zeropad_rejects_signal_longer_than_fft():
    g = GridSpec(fs=1000.0, f_min=0.0, f_max=10.0, df=10.0)  # nfft = 100
    with pytest.raises(ValueError):
        cafest.estimate("fft-zeropad", np.ones(200, complex), np.ones(200, complex), g)


def test_estimate_diagnostics():
    g = GridSpec(fs=600e3, f_min=0.0, f_max=100.0, df=1.0)
    p = generate(SignalSpec(n=256, shift=40.0), seed=1)
    r = cafest.estimate("fft-zeropad", p.ref, p.rx, g)
    d = r.diagnostics
    assert d["implementation"] == "library" and d["backend_counts"]["fft_calls"] == 1
    assert d["backend_counts"]["fft_lengths"] == [(600_000, 1, "fwd")]
    assert set(d["stage_time"]) == {"pre", "fft", "mid", "post"} and r.caf is None

"""Generator: constant envelope, phase continuity, SNR, delay and shift, reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from cafest.signals import SignalSpec, empirical_snr_db, envelope, generate

FS, R = 600e3, 9600.0


def test_msk_constant_envelope_and_continuous_phase():
    p = generate(SignalSpec(n=20000, delay=3.7), seed=1)
    assert np.max(np.abs(np.abs(p.ref_clean) - 1.0)) < 1e-12
    n = np.arange(20000)
    base = p.ref_clean * np.exp(-2j * np.pi * 30e3 * (n - 3.7) / FS)  # remove carrier
    dphi = np.angle(base[1:] * np.conj(base[:-1]))
    assert np.max(np.abs(dphi)) <= 0.5 * np.pi * R / FS * (1 + 1e-9)  # |dphi| <= (pi/2) / (T fs): no phase jumps


@pytest.mark.parametrize("mod,vals", [("psk2", 2), ("psk4", 4), ("qam16", 3)])
def test_other_modulations(mod, vals):
    p = generate(SignalSpec(modulation=mod, n=20000), seed=2)
    base = p.ref_clean * np.exp(-2j * np.pi * 30e3 * np.arange(20000) / FS)
    if mod == "qam16":
        assert len(np.unique(np.round(np.abs(base), 9))) == 3
        assert abs(np.mean(np.abs(base) ** 2) - 1.0) < 0.05  # unit mean power
    else:
        assert np.max(np.abs(np.abs(base) - 1.0)) < 1e-12
        octants = np.unique(np.mod(np.round(np.angle(base) / (np.pi / 4)), 8))
        assert len(octants) == vals


def test_psk4_phases_follow_the_symbol_table():
    p = generate(SignalSpec(modulation="psk4", n=20000), seed=3)
    base = p.ref_clean * np.exp(-2j * np.pi * 30e3 * np.arange(20000) / FS)
    octants = np.mod(np.round(np.angle(base) / (np.pi / 4)), 8)
    assert np.max(np.abs(np.angle(base) / (np.pi / 4) - np.round(np.angle(base) / (np.pi / 4)))) < 1e-8
    assert set(np.unique(octants)) == {1.0, 3.0, 5.0, 7.0}


@pytest.mark.parametrize("snr", [-5.0, 0.0, 10.0, 20.0])
def test_snr_ensemble_and_single_realisation(snr):
    n, reps = 10000, 200
    spec = SignalSpec(n=n, snr_db=snr, noisy="both")
    ratios, rel_dev = [], []
    for r in range(reps):
        p = generate(spec, seed=np.random.SeedSequence([7, r]))
        w = p.rx - p.rx_clean
        ratios.append(np.mean(np.abs(w) ** 2) / p.noise_var)
        rel_dev.append(abs(np.mean(np.abs(p.ref - p.ref_clean) ** 2) / p.noise_var - 1))
    assert abs(np.mean(ratios) - 1.0) < 0.01  # ensemble mean within 1%
    assert np.mean(np.array(rel_dev) < 5 / np.sqrt(n)) > 0.99  # per-realisation deviation within 5 sigma
    p = generate(spec, seed=123)
    assert abs(empirical_snr_db(p.rx_clean, p.rx) - snr) < 20 * np.log10(1 + 5 / np.sqrt(n))  # 5 sigma


def test_noise_is_circular_complex_gaussian():
    p = generate(SignalSpec(n=200000, snr_db=0.0), seed=4)
    w = p.rx - p.rx_clean
    assert abs(np.var(w.real) / np.var(w.imag) - 1) < 0.02
    assert abs(np.mean(w.real * w.imag)) / np.var(w.real) < 0.02
    assert abs(np.mean(w)) < 5 * np.sqrt(p.noise_var / len(w))


def test_noisy_modes():
    spec = SignalSpec(n=1000, snr_db=5.0)
    assert np.array_equal(generate(spec, 1).ref, generate(spec, 1).ref_clean)  # clean reference
    pb = generate(SignalSpec(n=1000, snr_db=5.0, noisy="both"), 1)
    assert not np.array_equal(pb.ref, pb.ref_clean)
    assert not np.allclose(pb.ref - pb.ref_clean, pb.rx - pb.rx_clean)  # independent noise
    with pytest.raises(ValueError):
        generate(SignalSpec(n=10, snr_db=5.0, noisy="x"), 1)


def test_integer_delay_is_a_shift_of_the_same_signal():
    a = generate(SignalSpec(n=3000, delay=0.0), seed=9).ref_clean
    b = generate(SignalSpec(n=3000, delay=125.0), seed=9).ref_clean  # 125 samples = 2 bits
    np.testing.assert_allclose(b[125:], a[:-125], atol=1e-12)


def test_fractional_delay_on_a_shifted_time_axis():
    half = generate(SignalSpec(n=2000, delay=0.5), seed=9).ref_clean
    fine = generate(SignalSpec(n=4000, fs=2 * FS), seed=9).ref_clean  # same S(t) sampled at 2 fs, delay 0
    np.testing.assert_allclose(half[1:], fine[1:-1:2][: len(half) - 1], atol=1e-12)


def test_shift_and_phase_applied_exactly():
    spec = SignalSpec(n=5000, delay=2.25, shift=1234.4, phi=0.7)
    p = generate(spec, seed=5)
    n = np.arange(5000)
    np.testing.assert_allclose(p.rx_clean, p.ref_clean * np.exp(1j * (2 * np.pi * 1234.4 * n / FS + 0.7)), atol=1e-13)


def test_known_shift_recovered_on_nodes_and_between():
    import cafest
    from cafest import GridSpec

    g = GridSpec(fs=FS, f_min=0.0, f_max=10000.0, df=1.0)
    for shift in (5000.0, 1234.4, 9999.5):
        p = generate(SignalSpec(n=10000, shift=shift, delay=1.3), seed=6)
        r = cafest.estimate("fft-zeropad", p.ref, p.rx, g)
        assert abs(r.f_hat - shift) <= 0.5 + 1e-9


def test_reproducible_bitwise_and_seed_sensitivity():
    spec = SignalSpec(n=4000, snr_db=3.0, noisy="both", shift=77.7, delay=0.4)
    a, b, c = generate(spec, 11), generate(spec, 11), generate(spec, 12)
    for x, y in ((a.ref, b.ref), (a.rx, b.rx), (a.ref_clean, b.ref_clean)):
        assert x.tobytes() == y.tobytes()
    assert a.rx.tobytes() != c.rx.tobytes()
    ss = np.random.SeedSequence(5)
    assert generate(spec, ss).rx.tobytes() == generate(spec, np.random.SeedSequence(5)).rx.tobytes()


def test_symbols_do_not_depend_on_snr_stream():
    a = generate(SignalSpec(n=3000), 8).ref_clean
    b = generate(SignalSpec(n=3000, snr_db=0.0, noisy="both"), 8).ref_clean
    assert a.tobytes() == b.tobytes()


def test_arrays_are_c_contiguous_complex128():
    p = generate(SignalSpec(n=100, snr_db=1.0), 0)
    for x in (p.ref, p.rx, p.ref_clean, p.rx_clean):
        assert x.dtype == np.complex128 and x.flags.c_contiguous


def test_negative_time_too_early_is_rejected():
    with pytest.raises(ValueError):
        envelope(SignalSpec(), np.array([-1.0]), np.random.default_rng(0))


def test_unknown_modulation_is_rejected_with_its_name():
    with pytest.raises(ValueError, match="unknown modulation 'qam64'"):
        generate(SignalSpec(modulation="qam64", n=100), seed=1)

"""filterbank-overlap-save / filterbank-scipy against scipy, np.convolve, the definition and reference/; mutation
checks."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import scipy.signal

import cafest
from cafest import GridSpec, filter_bank
from cafest.methods import filterbank_overlap_save as fb_overlap_save
from cafest.methods import filterbank_scipy as fb_scipy
from cafest.signals import SignalSpec, generate
from reference.direct import caf_direct
from reference.filterbank_ref import bank_ref, caf_bank_ref, linear_conv_direct, overlap_save_ref

RNG = np.random.default_rng(np.random.SeedSequence(33))


def cx(n):
    return RNG.standard_normal(n) + 1j * RNG.standard_normal(n)


# ---- the overlap-save scheme itself (reference) against direct and scipy convolution
@pytest.mark.parametrize(
    "nx,m,nfft",
    [
        (37, 5, 9),
        (64, 8, 16),
        (101, 13, 32),
        (50, 1, 4),
        (1, 1, 1),
        (9, 9, 9),
        (200, 31, 64),
        (7, 3, 5),
        (1000, 100, 255),
        (3, 8, 16),  # signal shorter than the filter
        (1, 5, 8),  # one-sample signal
        (20, 5, 5),  # nfft == m: step 1, one new output per section
        (20, 5, 6),  # nfft == m + 1: step 2
        (16, 5, 8),  # full output length 20 is an exact multiple of the step 4: no partial last section
        (10, 3, 64),  # one section is far longer than the whole output
        (50, 1, 1),  # one-sample filter with nfft 1
    ],
)
def test_overlap_save_reference_equals_linear_convolution(nx, m, nfft):
    x, h = cx(nx), cx(m)
    got = overlap_save_ref(x, h, nfft)
    np.testing.assert_allclose(got, linear_conv_direct(x, h), atol=1e-10)
    np.testing.assert_allclose(got, scipy.signal.oaconvolve(x, h), atol=1e-10)
    np.testing.assert_allclose(got, scipy.signal.fftconvolve(x, h), atol=1e-10)


def test_overlap_save_reference_equals_linear_convolution_for_random_sizes():
    """Seeded random sizes on top of the hand-picked edge cases above; the sizes are in the failure message."""
    rng = np.random.default_rng(np.random.SeedSequence(34))  # own generator: the shared RNG stays untouched
    for _ in range(50):
        nx, m = int(rng.integers(1, 200)), int(rng.integers(1, 40))
        nfft = int(rng.integers(m, 4 * m + 64))  # nfft >= m is required by the scheme
        x = rng.standard_normal(nx) + 1j * rng.standard_normal(nx)
        h = rng.standard_normal(m) + 1j * rng.standard_normal(m)
        got = overlap_save_ref(x, h, nfft)
        np.testing.assert_allclose(got, linear_conv_direct(x, h), atol=1e-10, err_msg=f"nx={nx}, m={m}, nfft={nfft}")


# ---- filterbank-overlap-save over ALL lags (section boundaries included) against np.convolve per filter
@pytest.mark.parametrize(
    "m,nx,c", [(5, 23, 1), (7, 40, 2), (8, 64, 8), (13, 51, 3), (1, 10, 1), (6, 6, 1), (9, 100, 4)]
)
def test_filterbank_overlap_save_all_lags_vs_convolve(m, nx, c):
    ref, rx = cx(m), cx(nx)
    freqs = np.array([-1500.0, -3.5, 0.0, 777.25, 2500.0])
    lags = (-(m - 1), nx - 1)
    out, plan = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, c=c)
    exp = caf_bank_ref(ref, rx, freqs, 600e3, np.arange(lags[0], lags[1] + 1))
    np.testing.assert_allclose(out, exp, rtol=1e-10, atol=1e-10)
    assert plan["n_blocks"] >= 1


def test_filterbank_overlap_save_and_lib_all_lags_agree_and_match_definition():
    ref, rx = cx(31), cx(120)
    freqs = np.linspace(-5000, 5000, 11)
    lags = (-30, 119)
    a, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, c=2)
    b = fb_scipy.caf_filterbank_scipy(ref, rx, freqs, 600e3, lags)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    for i, lag in enumerate(range(lags[0], lags[1] + 1)):
        np.testing.assert_allclose(a[i], caf_direct(ref, rx, freqs, 600e3, lag), rtol=1e-9, atol=1e-9)


def test_bank_matches_reference_bank_even_for_huge_phases():
    ref = cx(200)
    freqs = np.array([0.0, 1.0, 9999.0, -9999.0])
    np.testing.assert_allclose(filter_bank.bank(ref, freqs, 600e3), bank_ref(ref, freqs, 600e3), atol=1e-12)
    fine = filter_bank.bank(ref, np.array([123456.789]), 600e3)  # k*f up to 2.4e7: reduced phase stays exact
    np.testing.assert_allclose(fine, bank_ref(ref, np.array([123456.789]), 600e3), atol=1e-9)


def test_lag_window_and_chunking_do_not_change_values():
    ref, rx = cx(20), cx(80)
    freqs = np.linspace(0, 4000, 13)
    full, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, (-19, 79), c=2)
    part, plan = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, (10, 33), c=2, mem_budget_mb=0.001)
    assert plan["filters_per_chunk"] == 1
    np.testing.assert_allclose(part, full[10 + 19 : 33 + 19 + 1], rtol=1e-11, atol=1e-12)


def test_lags_out_of_range_rejected():
    with pytest.raises(ValueError):
        fb_overlap_save.caf_filterbank_overlap_save(cx(5), cx(10), np.array([0.0]), 600e3, (-5, 0))
    with pytest.raises(ValueError):
        fb_overlap_save.caf_filterbank_overlap_save(cx(5), cx(10), np.array([0.0]), 600e3, (0, 10))


# ---- known delay through the public API
GRID = GridSpec(fs=600e3, f_min=0.0, f_max=3000.0, df=100.0)


def _pair(seed=1, n=300, snr=10.0, **kw):
    return generate(SignalSpec(n=n, snr_db=snr, shift=1234.4, delay=0.3, **kw), seed=seed)


@pytest.mark.parametrize("c", [1, 2, 4, 8])
def test_filterbank_overlap_save_known_delay_equals_lib_and_definition(c):
    p = _pair()
    a = cafest.estimate("filterbank-overlap-save", p.ref, p.rx, GRID, keep_caf=True, c=c)
    b = cafest.estimate("filterbank-scipy", p.ref, p.rx, GRID, keep_caf=True)
    np.testing.assert_allclose(a.caf, b.caf, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(a.caf, caf_direct(p.ref, p.rx, GRID.freqs(), GRID.fs), rtol=1e-9, atol=1e-7)
    assert a.f_hat == b.f_hat


def test_inputs_not_modified_and_no_silent_copy_flags():
    p = _pair()
    h0 = [hashlib.sha256(x.tobytes()).hexdigest() for x in (p.ref, p.rx)]
    for m in ("fft-unpadded", "fft-zeropad", "parabolic-interp", "czt", "filterbank-overlap-save", "filterbank-scipy"):
        r = cafest.estimate(m, p.ref, p.rx, GRID)
        assert r.diagnostics["input_copied"] is False
    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in (p.ref, p.rx)] == h0


def test_noncontiguous_and_wrong_dtype_are_converted_explicitly():
    p = _pair()
    base = cafest.estimate("filterbank-scipy", p.ref, p.rx, GRID, keep_caf=True)
    wide_ref = np.stack([p.ref, p.ref], axis=1)[:, 0]  # strided view
    wide_rx = np.repeat(p.rx, 2)[::2]
    assert not wide_ref.flags.c_contiguous or not wide_rx.flags.c_contiguous
    r = cafest.estimate("filterbank-scipy", wide_ref, wide_rx, GRID, keep_caf=True)
    assert r.diagnostics["input_copied"] is True
    np.testing.assert_array_equal(r.caf, base.caf)
    r32 = cafest.estimate("fft-zeropad", p.ref.astype(np.complex64), p.rx.astype(np.complex64), GRID)
    assert r32.diagnostics["input_copied"] is True
    rr = cafest.estimate("fft-zeropad", p.ref.real.copy(), p.rx.real.copy(), GRID)  # real input is converted, flagged
    assert rr.diagnostics["input_copied"] is True


# ---- mutations: the comparison must FAIL when the algorithm is broken
def _agree(a, b):
    return np.allclose(a, b, rtol=1e-8, atol=1e-8)


def _reference_caf(p):
    return caf_direct(p.ref, p.rx, GRID.freqs(), GRID.fs)


@pytest.mark.parametrize("target", ["overlap-save", "scipy"])
def test_mutation_missing_conj_is_detected(monkeypatch, target):
    p = _pair()
    monkeypatch.setattr(filter_bank, "conj_ref", lambda r: r)
    got = cafest.estimate(
        "filterbank-overlap-save" if target == "overlap-save" else "filterbank-scipy", p.ref, p.rx, GRID, keep_caf=True
    ).caf
    assert not _agree(got, _reference_caf(p))


@pytest.mark.parametrize("target", ["overlap-save", "scipy"])
def test_mutation_index_shift_is_detected(monkeypatch, target):
    p = _pair()
    monkeypatch.setattr(filter_bank, "out_index", lambda lag, m: lag + m)  # off by one
    got = cafest.estimate(
        "filterbank-overlap-save" if target == "overlap-save" else "filterbank-scipy", p.ref, p.rx, GRID, keep_caf=True
    ).caf
    assert not _agree(got, _reference_caf(p))


def test_mutation_swapped_arguments_is_detected():
    p = _pair()
    got = cafest.estimate("filterbank-overlap-save", p.rx, p.ref, GRID, keep_caf=True).caf
    assert not _agree(got, _reference_caf(p))


def test_mutation_discard_side_in_overlap_save_is_detected(monkeypatch):
    ref, rx = cx(9), cx(40)
    freqs = np.array([0.0, 500.0])
    lags = (-8, 39)
    exp = caf_bank_ref(ref, rx, freqs, 600e3, np.arange(-8, 40))
    ok, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, c=1)
    assert _agree(ok, exp)
    monkeypatch.setattr(filter_bank, "valid_slice", lambda nfft, m: slice(0, nfft - m + 1))  # discard the LAST m-1
    bad, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, c=1)
    assert not _agree(bad, exp)


# ---- filter bank vs reference/; workspace and argument contract
def test_bank_matches_reference_for_every_width():
    ref = cx(257)
    freqs = np.array([0.0, 1.0, -37.5, 9999.0, -9999.0, 123456.789])
    for width in (257, 600):
        h = filter_bank.bank(ref, freqs, 600e3, width)
        assert h.shape == (len(freqs), width) and h.dtype == np.complex128
        np.testing.assert_allclose(h[:, :257], bank_ref(ref, freqs, 600e3), rtol=1e-9, atol=1e-9)
        assert np.all(h[:, 257:] == 0)


@pytest.mark.parametrize("m", [1, 2, 3, 10])
def test_bank_small_sizes_and_workspace_reuse(m):
    ref, freqs = cx(m), np.array([5.0, -5.0])
    ws = np.full((4, m + 3), 7.0 + 0j)
    h = filter_bank.bank(ref, freqs, 1000.0, m + 3, out=ws)
    expected = np.zeros((2, m + 3), complex)
    expected[:, :m] = bank_ref(ref, freqs, 1000.0)
    np.testing.assert_allclose(h, expected, atol=1e-13)
    assert np.shares_memory(h, ws) and np.all(ws[2:] == 7.0)  # only the requested rows are touched


def test_bank_does_not_modify_inputs_and_rejects_bad_arguments():
    ref, freqs = cx(16), np.arange(3.0)
    h0 = (hashlib.sha256(ref.tobytes()).hexdigest(), hashlib.sha256(freqs.tobytes()).hexdigest())
    filter_bank.bank(ref, freqs, 600e3, 20)
    assert (hashlib.sha256(ref.tobytes()).hexdigest(), hashlib.sha256(freqs.tobytes()).hexdigest()) == h0
    with pytest.raises(ValueError, match="smaller than the reference length"):
        filter_bank.bank(ref, freqs, 600e3, 10)  # width < M
    with pytest.raises(ValueError, match="out must be"):
        filter_bank.bank(ref, freqs, 600e3, 20, out=np.empty((3, 20), np.complex64))  # wrong dtype
    with pytest.raises(ValueError, match="out must be"):
        filter_bank.bank(ref, freqs, 600e3, 20, out=np.empty((2, 20), complex))  # too few rows
    with pytest.raises(ValueError, match="out must be"):
        filter_bank.bank(ref, freqs, 600e3, 20, out=np.empty((3, 21), complex))  # wrong width


def test_overlap_save_section_length_must_cover_the_reference():
    m = 16
    ref, rx = cx(m), cx(40)
    freqs, lags = np.array([0.0, 1000.0, 2000.0]), (-5, 10)
    with pytest.raises(ValueError, match=rf"got nfft={m - 1}, len\(ref\)={m}"):
        fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, nfft=m - 1)
    # nfft == len(ref) is the smallest allowed length (one new output per section); it only affects speed, not the CAF
    smallest, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, nfft=m)
    default, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags)
    np.testing.assert_allclose(smallest, default, rtol=1e-10, atol=1e-10 * np.abs(default).max())
    expected = np.stack([caf_direct(ref, rx, freqs, 600e3, lag) for lag in range(lags[0], lags[1] + 1)])
    np.testing.assert_allclose(smallest, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def test_overlap_save_nfft_is_checked_through_the_public_api_too():
    p = _pair(n=64)
    with pytest.raises(ValueError, match=r"nfft must be >= len\(ref\)"):
        cafest.estimate("filterbank-overlap-save", p.ref, p.rx, GRID, nfft=63)


@pytest.mark.parametrize("nfft", [None, 16, 40, 128])
@pytest.mark.parametrize("lags", [(0, 10), (-15, 3), (60, 70), (150, 199)])
def test_overlap_save_when_rx_is_much_longer_than_the_lag_window(nfft, lags):
    # Before the fix the sections of a short window did not reach the end of rx and copying all of rx into the
    # buffer failed with "could not broadcast"; the other methods handled the same input.
    m, nx = 16, 200
    ref, rx = cx(m), cx(nx)
    freqs = np.array([0.0, 1000.0, 2000.0])
    got, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, nfft=nfft)
    expected = np.stack([caf_direct(ref, rx, freqs, 600e3, lag) for lag in range(lags[0], lags[1] + 1)])
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def test_overlap_save_default_parameters_with_a_long_rx_through_the_public_api():
    m, nx, delay = 16, 200, 7
    ref = cx(m)
    rx = np.zeros(nx, complex)
    rx[delay : delay + m] = ref
    r = cafest.estimate("filterbank-overlap-save", ref, rx, GRID, lags=(0, 10))
    assert r.tau_hat == delay


def test_rx_lengths_around_the_end_of_the_section_buffer_are_all_accepted():
    # The buffer holds the sections that cover the lag window, and rx is copied only as far as it fits: check the
    # lengths on both sides of the exact capacity, where the number of copied samples switches from len(rx) to it.
    m, lags, c = 8, (0, 5), 2
    ref, freqs = cx(m), np.array([0.0, 900.0])
    _, plan = fb_overlap_save.caf_filterbank_overlap_save(ref, cx(m + lags[1]), freqs, 600e3, lags, c=c)
    last_block = (lags[1] + m - 1) // plan["step"]  # the output index of the last lag, divided by the step
    capacity = (last_block + 1) * plan["step"] + plan["nfft"] - (m - 1)  # samples of rx the buffer can hold
    for nx in (capacity - 1, capacity, capacity + 1, capacity + 5 * plan["nfft"]):
        rx = cx(nx)
        got, _ = fb_overlap_save.caf_filterbank_overlap_save(ref, rx, freqs, 600e3, lags, c=c)
        expected = caf_bank_ref(ref, rx, freqs, 600e3, np.arange(lags[0], lags[1] + 1))
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10, err_msg=f"len(rx) = {nx}")

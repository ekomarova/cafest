"""capon-burg, capon-sample and music: invalid orders and fine grids are rejected before anything large is allocated.

A short signal has a very wide coarse bin (fs/N), so the fine grid around the coarse peak is very long. Before these
checks, capon-burg with len(ref) = 2 and order = 50 asked for about 47 GB and the operating system killed the process.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import cafest
from cafest import GridSpec, pseudospectra
from cafest.methods import capon_music
from cafest.signals import SignalSpec, generate
from reference.capon_burg_ref import burg_loops

FS = 600e3
GRID = GridSpec(FS, 0.0, 3000.0, 100.0)
METHODS = ["capon-burg", "capon-sample", "music"]
COMPLEX_BYTES = np.dtype(np.complex128).itemsize


def noise(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.fixture
def no_fine_grid(monkeypatch):
    """Fail the test, instead of allocating, if a method builds its fine grid."""

    def boom(*args, **kwargs):
        raise AssertionError("the fine grid was built before the arguments were checked")

    monkeypatch.setattr(capon_music, "fine_grid", boom)


# ---- the numerics: order limits of the building blocks


@pytest.mark.parametrize("order", [-1, 16, 100])
def test_burg_rejects_an_order_outside_0_to_len_minus_1(order):
    with pytest.raises(ValueError, match=rf"got order={order}, len\(x\)=16"):
        pseudospectra.burg(noise(16, 1), order)


@pytest.mark.parametrize("order", [0, 1, 7, 15])
def test_burg_accepts_orders_up_to_len_minus_1_and_matches_the_slow_reference(order):
    x = noise(16, 2)
    a, p_err = pseudospectra.burg(x, order)
    a_ref, p_ref = burg_loops(x, order)
    np.testing.assert_allclose(a, a_ref, rtol=1e-9, atol=1e-9)
    # at order len - 1 the last stage predicts one sample exactly, so p_err is rounding noise of the order eps * power
    assert p_err == pytest.approx(p_ref, abs=1e-12 * np.mean(np.abs(x) ** 2))


@pytest.mark.parametrize("p", [0, -1, 17, 100])
def test_acm_sample_and_capon_burg_reject_an_order_outside_1_to_len(p):
    x, f = noise(16, 3), np.array([0.0])
    with pytest.raises(ValueError, match=rf"got p={p}, len\(x\)=16"):
        pseudospectra.acm_sample(x, p)
    with pytest.raises(ValueError, match=rf"got p={p}, len\(x\)=16"):
        pseudospectra.capon_burg_pseudospectrum(x, p, f, FS)


def test_the_largest_order_equal_to_the_signal_length_still_gives_a_finite_positive_spectrum():
    x, f = noise(16, 4), np.linspace(-0.5, 0.5, 9)
    assert pseudospectra.acm_sample(x, 16).shape == (16,)
    pk = pseudospectra.capon_burg_pseudospectrum(x, 16, f, 1.0)
    assert np.all(np.isfinite(pk)) and np.all(pk > 0.0)


@pytest.mark.parametrize("nsig", [0, 8, 9])
def test_noise_subspace_rejects_a_signal_dimension_outside_1_to_order_minus_1(nsig):
    cov = pseudospectra.toeplitz_hermitian(pseudospectra.acm_sample(noise(64, 5), 8))
    with pytest.raises(ValueError, match=rf"got nsig={nsig}, order=8"):
        pseudospectra.noise_subspace(cov, nsig=nsig)


def test_noise_subspace_accepts_the_largest_signal_dimension_and_rejects_an_unknown_driver():
    cov = pseudospectra.toeplitz_hermitian(pseudospectra.acm_sample(noise(64, 6), 8))
    vecs, _, m = pseudospectra.noise_subspace(cov, nsig=7)
    assert m == 7 and vecs.shape == (8, 1)
    with pytest.raises(ValueError, match="got 'qr'"):
        pseudospectra.noise_subspace(cov, driver="qr")


# ---- the methods through cafest.estimate


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 3, 10])
@pytest.mark.parametrize("excess", [1, 40])
def test_an_order_longer_than_the_signal_is_rejected_before_the_fine_grid_is_built(method, n, excess, no_fine_grid):
    order = n + excess
    with pytest.raises(ValueError, match=rf"got p={order}, len\(x\)={n}"):
        cafest.estimate(method, np.ones(n, complex), np.ones(n, complex), GRID, order=order)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("order", [0, -3])
def test_an_order_below_1_is_rejected(method, order, no_fine_grid):
    p = generate(SignalSpec(n=200, snr_db=20.0, shift=1000.0), seed=1)
    with pytest.raises(ValueError, match=rf"got p={order}, len\(x\)=200"):
        cafest.estimate(method, p.ref, p.rx, GRID, order=order)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("step_hz", [0.0, -0.01, math.nan])
def test_a_fine_grid_step_that_is_not_positive_is_rejected(method, step_hz, no_fine_grid):
    p = generate(SignalSpec(n=200, snr_db=20.0, shift=1000.0), seed=1)
    with pytest.raises(ValueError, match=r"step_hz must be > 0, got"):
        cafest.estimate(method, p.ref, p.rx, GRID, step_hz=step_hz)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 3])
def test_a_very_short_signal_with_the_default_order_hits_the_memory_limit(method, n, no_fine_grid):
    limit = f"{capon_music.MAX_FINE_BYTES / 2**30:.1f} GiB"
    with pytest.raises(ValueError, match=rf"fine grid of \d+ points .* the limit is {limit}"):
        cafest.estimate(method, np.ones(n, complex), np.ones(n, complex), GRID)


@pytest.mark.parametrize("method", METHODS)
def test_the_memory_limit_is_exactly_order_times_fine_points_times_16_bytes(method, monkeypatch):
    p = generate(SignalSpec(n=1000, snr_db=20.0, shift=1000.0), seed=1)
    kwargs = {"order": 20, "step_hz": 1.0}
    d = cafest.estimate(method, p.ref, p.rx, GRID, **kwargs).diagnostics
    need = d["order"] * d["n_fine"] * COMPLEX_BYTES

    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", need)  # exactly enough: allowed
    assert math.isfinite(cafest.estimate(method, p.ref, p.rx, GRID, **kwargs).f_hat)

    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", need - 1)  # one byte short: refused, naming the sizes
    with pytest.raises(ValueError, match=rf"fine grid of {d['n_fine']} points .* with order {d['order']} needs"):
        cafest.estimate(method, p.ref, p.rx, GRID, **kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_a_larger_step_or_a_narrower_band_brings_a_refused_grid_under_the_limit(method, monkeypatch):
    p = generate(SignalSpec(n=1000, snr_db=20.0, shift=1000.0), seed=1)
    order, small_limit = 20, 10_000  # bytes
    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", small_limit)
    # default step 0.01 Hz and a band of +-600 Hz: 120001 points, about 38 MB
    with pytest.raises(ValueError, match="increase step_hz"):
        cafest.estimate(method, p.ref, p.rx, GRID, order=order)
    # the remedies named in the message: a coarse step and a narrow band give 5 points, 20 * 5 * 16 = 1600 bytes
    r = cafest.estimate(
        method, p.ref, p.rx, GRID, order=order, step_hz=200.0, halfwidth_hz=300.0, halfwidth_min_bins=0.0
    )
    assert r.diagnostics["n_fine"] == 5 and order * 5 * COMPLEX_BYTES < small_limit
    assert math.isfinite(r.f_hat)


# ---- the per-call argument max_fine_bytes


@pytest.fixture
def case():
    """A signal, the arguments of a call with a small fine grid, and the bytes that call needs."""
    p = generate(SignalSpec(n=1000, snr_db=20.0, shift=1000.0), seed=1)
    kwargs = {"order": 20, "step_hz": 1.0}
    d = cafest.estimate("capon-sample", p.ref, p.rx, GRID, **kwargs).diagnostics
    return p, kwargs, d["order"] * d["n_fine"] * COMPLEX_BYTES, d["n_fine"]


@pytest.mark.parametrize("method", METHODS)
def test_max_fine_bytes_is_the_exact_limit_of_one_call_and_leaves_the_module_value_alone(method, case):
    p, kwargs, need, n_fine = case
    default = cafest.estimate(method, p.ref, p.rx, GRID, **kwargs)

    allowed = cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=need, **kwargs)  # exactly enough
    assert allowed.f_hat == default.f_hat  # the limit changes nothing but the check

    with pytest.raises(ValueError, match=rf"fine grid of {n_fine} points .* needs .*max_fine_bytes"):
        cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=need - 1, **kwargs)  # one byte short
    assert capon_music.MAX_FINE_BYTES == 2**30


@pytest.mark.parametrize("method", METHODS)
def test_max_fine_bytes_wins_over_the_module_value_in_both_directions(method, case, monkeypatch):
    p, kwargs, need, _ = case
    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", need - 1)  # the module value alone would refuse the call
    with pytest.raises(ValueError, match="the limit is"):
        cafest.estimate(method, p.ref, p.rx, GRID, **kwargs)
    assert math.isfinite(cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=need, **kwargs).f_hat)

    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", 2**40)  # the module value alone would allow the call
    with pytest.raises(ValueError, match="the limit is"):
        cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=need - 1, **kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_infinite_max_fine_bytes_lifts_the_limit(method, case, monkeypatch):
    p, kwargs, need, _ = case
    monkeypatch.setattr(capon_music, "MAX_FINE_BYTES", need - 1)
    assert math.isfinite(cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=math.inf, **kwargs).f_hat)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", [0, -1, -1.5, math.nan])
def test_max_fine_bytes_that_is_not_positive_is_rejected(method, value, no_fine_grid):
    p = generate(SignalSpec(n=200, snr_db=20.0, shift=1000.0), seed=1)
    with pytest.raises(ValueError, match=r"max_fine_bytes must be > 0, got"):
        cafest.estimate(method, p.ref, p.rx, GRID, max_fine_bytes=value)


@pytest.mark.parametrize("method", METHODS)
def test_max_fine_bytes_reaches_the_refiner_when_a_lag_window_is_searched(method, case):
    p, kwargs, need, _ = case
    # rx is longer than ref, so the coarse lag search runs first; which lag it finds does not matter here (the test
    # signal is so oversampled that lags 0..5 look alike), only that the refiner then receives the limit
    rx = np.concatenate([np.zeros(3, complex), p.rx])
    r = cafest.estimate(method, p.ref, rx, GRID, lags=(0, 5), max_fine_bytes=need, **kwargs)
    assert r.diagnostics["two_stage"] and math.isfinite(r.f_hat)
    with pytest.raises(ValueError, match="the limit is"):
        cafest.estimate(method, p.ref, rx, GRID, lags=(0, 5), max_fine_bytes=need - 1, **kwargs)

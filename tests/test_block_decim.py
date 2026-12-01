"""block-decim: block-decimated CAF: d = 1 is the exact CAF, d > 1 equals the definition of the decimated sum, all lags
at once."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.methods import block_decim
from cafest.signals import SignalSpec, generate
from reference.block_decim_ref import caf_decimated_ref
from reference.direct import caf_direct

FS = 600e3
RNG = np.random.default_rng(np.random.SeedSequence(88))


def cx(n):
    return RNG.standard_normal(n) + 1j * RNG.standard_normal(n)


GRID = GridSpec(FS, -2000.0, 2000.0, 100.0)  # fs/(d*df) = 6000/d integer for d in 1,2,3,4,5,6,8,10...


def test_d1_equals_the_exact_caf_to_1e10_all_lags():
    m, nx = 40, 110
    ref, rx = cx(m), cx(nx)
    lags = (-(m - 1), nx - 1)
    got = cafest.estimate("block-decim", ref, rx, GRID, lags=lags, d=1, keep_caf=True).caf
    exp = np.stack([caf_direct(ref, rx, GRID.freqs(), FS, lag) for lag in range(lags[0], lags[1] + 1)])
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10 * np.abs(exp).max())


@pytest.mark.parametrize(
    "d,m,nx",
    [(d, m, nx) for d in [2, 3, 4, 5, 8] for m, nx in [(40, 110), (41, 97), (64, 64), (7, 30)] if d <= m],
)
def test_decimated_equals_its_definition_for_all_lags(d, m, nx):
    ref, rx = cx(m), cx(nx)
    lags = (-(m - 1), nx - 1)
    got = cafest.estimate("block-decim", ref, rx, GRID, lags=lags, d=d, keep_caf=True).caf
    exp = caf_decimated_ref(ref, rx, GRID.freqs(), FS, d, lags)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-10 * np.abs(exp).max())


def test_partial_lag_windows_row_blocks_and_memory_budget_do_not_change_values():
    m, nx = 96, 200
    ref, rx = cx(m), cx(nx)
    full = cafest.estimate("block-decim", ref, rx, GRID, lags=(-(m - 1), nx - 1), d=4, keep_caf=True).caf
    part = cafest.estimate("block-decim", ref, rx, GRID, lags=(10, 77), d=4, keep_caf=True).caf
    np.testing.assert_allclose(part, full[10 + m - 1 : 77 + m], rtol=1e-11, atol=1e-11 * np.abs(full).max())
    tiny = cafest.estimate("block-decim", ref, rx, GRID, lags=(10, 77), d=4, keep_caf=True, mem_budget_mb=0.001).caf
    np.testing.assert_allclose(tiny, part, rtol=1e-11, atol=1e-11 * np.abs(full).max())
    rb = cafest.estimate("block-decim", ref, rx, GRID, lags=(10, 77), d=4, keep_caf=True, row_block=3).caf
    np.testing.assert_allclose(rb, part, rtol=1e-11, atol=1e-11 * np.abs(full).max())


def test_known_delay_is_lag_zero():
    ref, rx = cx(120), cx(120)
    a = cafest.estimate("block-decim", ref, rx, GRID, d=4, keep_caf=True)
    b = cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 0), d=4, keep_caf=True)
    np.testing.assert_array_equal(a.caf, b.caf[0])
    np.testing.assert_allclose(a.caf, caf_decimated_ref(ref, rx, GRID.freqs(), FS, 4, (0, 0))[0], rtol=1e-10, atol=1e-9)


def test_finds_delay_and_shift_and_reports_memory():
    m, delay, shift = 240, 37, 1234.4
    ref = generate(SignalSpec(n=m), seed=3).ref_clean
    nx = delay + m + 50
    rx = np.zeros(nx, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * shift * np.arange(nx) / FS)
    r = cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 100), d=4)
    assert r.tau_hat == delay and abs(r.f_hat - shift) <= 50 + 1e-9
    assert r.diagnostics["p_matrix_bytes_max"] > 0 and r.diagnostics["caf_bytes"] == 101 * GRID.n_points * 16
    assert r.diagnostics["Lp"] == 1500 and r.diagnostics["L"] == 60


def test_argument_validation():
    ref, rx = cx(40), cx(80)
    with pytest.raises(ValueError):
        cafest.estimate("block-decim", ref, rx, GridSpec(FS, 0.0, 100000.0, 100.0), lags=(0, 10), d=8)  # band > fs/(2d)
    with pytest.raises(ValueError):
        cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 10), d=7)  # fs/(d*df) not an integer
    with pytest.raises(ValueError):
        cafest.estimate(
            "block-decim", ref, rx, GridSpec(FS, 0.0, 40000.0, 20000.0), lags=(0, 10), d=1
        )  # Lp = 30 < L = 40
    with pytest.raises(ValueError):
        cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 10), d=0)


def test_d_larger_than_the_reference_is_rejected():
    ref, rx = cx(7), cx(30)  # 7 // 8 = 0 blocks
    with pytest.raises(ValueError, match=r"d must satisfy 1 <= d <= len\(ref\) = 7, got d=8"):
        cafest.estimate("block-decim", ref, rx, GRID, lags=(-6, 29), d=8)


@pytest.mark.parametrize("d", [0, -3])
def test_d_below_one_is_rejected_with_its_value(d):
    ref, rx = cx(40), cx(110)
    with pytest.raises(ValueError, match=rf"d must satisfy 1 <= d <= len\(ref\) = 40, got d={d}"):
        cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 10), d=d)


def test_a_fractional_d_is_reported_as_given_not_as_truncated():
    ref, rx = cx(40), cx(110)
    with pytest.raises(ValueError, match=r"got d=0\.5"):
        cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 10), d=0.5)


def _differs(fn, exp):
    """True if the mutated run raises or no longer matches the reference."""
    try:
        return not np.allclose(fn(), exp, rtol=1e-9, atol=1e-9)
    except IndexError:
        return True


def test_mutations_are_detected(monkeypatch):
    m, nx = 40, 100
    ref, rx = cx(m), cx(nx)
    exp = caf_decimated_ref(ref, rx, GRID.freqs(), FS, 4, (0, 30))

    def run():
        return cafest.estimate("block-decim", ref, rx, GRID, lags=(0, 30), d=4, keep_caf=True).caf

    assert not _differs(run, exp)
    monkeypatch.setattr(block_decim, "_diag_shift", lambda q: q + 1)  # wrong diagonal
    assert _differs(run, exp)
    monkeypatch.undo()
    monkeypatch.setattr(block_decim, "conj_ref", lambda r: r)  # missing conj
    assert _differs(run, exp)


def test_frequency_step_after_decimation_is_fs_over_n0_not_fs_over_l():
    """Bins of the FFT of the L block sums are fs/(d L) = fs/N0 apart (fs = original rate), not fs/L."""
    m, d = 10000, 8
    n_blocks = m // d  # L = 1250
    df = FS / (d * n_blocks)  # 60 Hz: the unpadded bin spacing
    g = GridSpec(FS, 0.0, 166 * df, df)  # Lp = L: no zero padding at all
    shift = 83 * df  # 4980 Hz: exactly bin 83
    p = generate(SignalSpec(n=m, shift=shift), seed=1)
    r = cafest.estimate("block-decim", p.ref, p.rx, g, d=d)
    assert r.diagnostics["Lp"] == n_blocks
    assert r.f_hat == pytest.approx(shift)  # fs/(d L) per bin recovers the true frequency
    peak_bin = int(round(r.f_hat / df))
    assert peak_bin * FS / n_blocks != pytest.approx(
        shift
    )  # reading the same bin with a step fs/L would be off by the factor d
    assert peak_bin * FS / n_blocks == pytest.approx(d * shift)


def test_d1_at_full_scale_equals_fft_zeropad():
    p = generate(SignalSpec(n=10000, snr_db=10.0, shift=5000.3), seed=6)
    g = GridSpec(FS, 4980.0, 5020.0, 1.0)
    a = cafest.estimate("fft-zeropad", p.ref, p.rx, g, keep_caf=True).caf
    b = cafest.estimate("block-decim", p.ref, p.rx, g, d=1, keep_caf=True).caf
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-9 * np.abs(a).max())


def test_f_min_must_be_a_multiple_of_df_and_the_message_gives_both_numbers():
    ref, rx = cx(40), cx(110)
    off_node = GridSpec(FS, -2050.0, 1950.0, 100.0)  # everything else is valid: fs/(8*df) = 750 >= 5 blocks, in band
    with pytest.raises(ValueError, match=r"f_min must be a multiple of df, got f_min=-2050\.0, df=100\.0"):
        cafest.estimate("block-decim", ref, rx, off_node, lags=(0, 10), d=8)
    on_node = GridSpec(FS, -2000.0, 2000.0, 100.0)  # the same band moved to a node of the grid
    assert cafest.estimate("block-decim", ref, rx, on_node, lags=(0, 10), d=8).tau_hat is not None

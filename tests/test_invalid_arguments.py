"""Arguments that a method cannot use raise ValueError with the offending values: K, base, coarse, fine, acm, d,
the grid origin."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.methods import capon_music
from cafest.signals import SignalSpec, generate

FS = 600e3
GRID = GridSpec(FS, 0.0, 3000.0, 100.0)  # contains the DC bin, which every block-sum spectrum has
M = 100
K_METHODS = [
    "fft-unpadded",
    "parabolic-interp",
    "three-bin-interp",
    "hierarchical",
    "dtft-newton",
    "capon-burg",
    "capon-sample",
    "music",
]


def _pair():
    return generate(SignalSpec(n=M, snr_db=20.0, shift=1000.0), seed=1)


@pytest.mark.parametrize("method", K_METHODS)
@pytest.mark.parametrize("lags", [None, (0, 3)])
@pytest.mark.parametrize("k", [M // 2 + 1, M, 2 * M])
def test_k_that_leaves_fewer_than_two_blocks_is_rejected_with_k_and_the_length(method, lags, k):
    p = _pair()
    with pytest.raises(ValueError, match=rf"K = {k} too large for the signal length {M}"):
        cafest.estimate(method, p.ref, p.rx, GRID, lags=lags, k=k)


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_k_that_leaves_exactly_two_blocks_is_the_largest_allowed(lags):
    p = _pair()
    k = M // 2  # two blocks: the shortest spectrum with a bin at DC and one at the Nyquist rate of the block sums
    r = cafest.estimate("fft-unpadded", p.ref, p.rx, GRID, lags=lags, k=k, keep_caf=True)
    assert r.diagnostics["bin_hz"] == FS / k / 2 and np.isfinite(r.f_hat)


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_unknown_base_of_parabolic_interp_is_rejected_with_its_value(lags):
    p = _pair()
    with pytest.raises(ValueError, match=r"base must be 'fft-unpadded', 'fft-zeropad' or 'czt', got 'dft'"):
        cafest.estimate("parabolic-interp", p.ref, p.rx, GRID, lags=lags, base="dft")


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_unknown_coarse_method_of_hierarchical_is_rejected_with_its_value(lags):
    p = _pair()
    with pytest.raises(ValueError, match=r"coarse must be 'fft-unpadded' or 'parabolic-interp', got 'czt'"):
        cafest.estimate("hierarchical", p.ref, p.rx, GRID, lags=lags, coarse="czt")


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_unknown_fine_method_of_hierarchical_is_rejected_with_its_value(lags):
    p = _pair()
    msg = r"fine must be 'czt', 'filterbank-overlap-save' or 'filterbank-scipy', got 'fft-zeropad'"
    with pytest.raises(ValueError, match=msg):
        cafest.estimate("hierarchical", p.ref, p.rx, GRID, lags=lags, fine="fft-zeropad")


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_unknown_acm_of_capon_burg_is_rejected_with_its_value(lags):
    p = _pair()
    with pytest.raises(ValueError, match=r"acm must be 'sample' or 'burg', got 'toeplitz'"):
        cafest.estimate("capon-burg", p.ref, p.rx, GRID, lags=lags, acm="toeplitz")


@pytest.mark.parametrize("lags", [None, (0, 3)])
def test_unknown_acm_is_reported_before_the_other_arguments_are_checked(lags):
    p = _pair()
    huge_order = 10 * M  # also invalid, and checked after the coarse search
    with pytest.raises(ValueError, match=r"acm must be 'sample' or 'burg', got 'toeplitz'"):
        cafest.estimate("capon-burg", p.ref, p.rx, GRID, lags=lags, acm="toeplitz", order=huge_order)


def test_unknown_acm_is_rejected_before_the_coarse_search(monkeypatch):
    p = _pair()

    def fail(*args, **kwargs):
        raise AssertionError("the coarse search ran although acm is invalid")

    monkeypatch.setattr(capon_music, "_coarse", fail)
    with pytest.raises(ValueError, match=r"got 'toeplitz'"):
        cafest.estimate("capon-burg", p.ref, p.rx, GRID, acm="toeplitz")


def test_f_min_off_the_df_grid_of_an_fft_method_is_rejected_with_both_numbers():
    p = _pair()
    off_node = GridSpec(FS, 50.0, 3050.0, 100.0)  # the span is a multiple of df, the origin is half a step off
    with pytest.raises(
        ValueError, match=r"f_min must be a multiple of df for FFT-based methods, got f_min=50\.0, df=100\.0"
    ):
        off_node.bin_indices()
    with pytest.raises(ValueError, match=r"got f_min=50\.0, df=100\.0"):
        cafest.estimate("fft-zeropad", p.ref, p.rx, off_node)

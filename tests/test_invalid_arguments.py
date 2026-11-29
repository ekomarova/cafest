"""Arguments that a method cannot use raise ValueError with the offending values: K, base."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

FS = 600e3
GRID = GridSpec(FS, 0.0, 3000.0, 100.0)  # contains the DC bin, which every block-sum spectrum has
M = 100
K_METHODS = [
    "fft-unpadded",
    "parabolic-interp",
    "three-bin-interp",
    "hierarchical",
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

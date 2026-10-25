"""fft-zeropad, czt, filterbank-overlap-save, filterbank-scipy give the same CAF on one grid (complex128, rtol 1e-8) and
agree with the definition."""

from __future__ import annotations

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate
from reference.direct import caf_direct

FS = 600e3


def _caf(method, p, g, **kw):
    return cafest.estimate(method, p.ref, p.rx, g, keep_caf=True, **kw)


def _same(a, b):
    scale = np.max(np.abs(b))
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9 * scale)


@pytest.mark.parametrize("mod", ["msk", "psk2", "psk4", "qam16"])
@pytest.mark.parametrize("noisy,snr", [("rx", 10.0), ("both", -5.0), ("both", 20.0)])
def test_four_methods_same_caf_and_node(mod, noisy, snr):
    p = generate(SignalSpec(modulation=mod, n=400, snr_db=snr, noisy=noisy, shift=1234.4, delay=0.7), seed=3)
    g = GridSpec(FS, 0.0, 3000.0, 50.0)
    fft_zeropad = _caf("fft-zeropad", p, g)
    ref = caf_direct(p.ref, p.rx, g.freqs(), FS)
    _same(fft_zeropad.caf, ref)
    for name, kw in (("czt", {}), ("filterbank-overlap-save", {"c": 2}), ("filterbank-scipy", {})):
        r = _caf(name, p, g, **kw)
        _same(r.caf, fft_zeropad.caf)
        assert r.f_hat == fft_zeropad.f_hat  # peaks in the same grid node


def test_negative_frequencies_and_sign():
    p = generate(SignalSpec(n=500, snr_db=15.0, shift=-2210.0), seed=4)
    g = GridSpec(FS, -4000.0, 1000.0, 10.0)
    res = {
        m: _caf(m, p, g, **kw)
        for m, kw in (("fft-zeropad", {}), ("czt", {}), ("filterbank-overlap-save", {"c": 4}), ("filterbank-scipy", {}))
    }
    for r in res.values():
        _same(r.caf, res["fft-zeropad"].caf)
        assert r.f_hat == -2210.0


def test_non_aligned_grid_is_accepted_by_chirp_z_filterbank_and_rejected_by_fft_zeropad():
    p = generate(SignalSpec(n=300, snr_db=10.0, shift=1500.3), seed=5)
    g = GridSpec(FS, 1000.123, 1000.123 + 0.37 * 800, 0.37)  # fs/df is not an integer
    with pytest.raises(ValueError):
        cafest.estimate("fft-zeropad", p.ref, p.rx, g)
    ref = caf_direct(p.ref, p.rx, g.freqs(), FS)
    for name, kw in (("czt", {}), ("filterbank-overlap-save", {"c": 2}), ("filterbank-scipy", {})):
        _same(_caf(name, p, g, **kw).caf, ref)


@pytest.mark.parametrize("c", [1, 8])
def test_full_scale_band_1hz(c):
    """N = 10000, fs = 600 kHz, step 1 Hz, band around the shift (the full 0..10 kHz band is not run here)."""
    p = generate(SignalSpec(n=10000, snr_db=10.0, shift=5000.3, delay=1.1), seed=6)
    g = GridSpec(FS, 4980.0, 5020.0, 1.0)
    fft_zeropad = _caf("fft-zeropad", p, g)
    for name, kw in (("czt", {}), ("filterbank-overlap-save", {"c": c}), ("filterbank-scipy", {})):
        r = _caf(name, p, g, **kw)
        _same(r.caf, fft_zeropad.caf)
        assert r.f_hat == fft_zeropad.f_hat == 5000.0

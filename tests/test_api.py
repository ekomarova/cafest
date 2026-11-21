"""Public API: registry, estimate() with and without lags, package hygiene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

ROOT = Path(__file__).resolve().parents[1]

COMMON_DIAGNOSTICS = {"input_copied", "stage_time"}
UNKNOWN_DELAY_DIAGNOSTICS = {"caf_bytes", "lags", "n_lags"}
STAGE_NAMES = {"pre", "fft", "mid", "post"}


def test_registry_contents():
    m = cafest.list_methods()
    assert sorted(m) == [
        "block-decim",
        "capon-burg",
        "capon-sample",
        "czt",
        "fft-unpadded",
        "fft-zeropad",
        "filterbank-overlap-save",
        "filterbank-scipy",
        "hierarchical",
        "music",
        "parabolic-interp",
        "three-bin-interp",
    ]


def test_every_method_runs_in_known_delay_and_reports_the_diagnostics():
    p = generate(SignalSpec(n=1000, snr_db=20.0, shift=1234.4, delay=0.3), seed=1)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    for name in cafest.list_methods():
        kw = {"order": 50} if name in ("capon-burg", "capon-sample", "music") else {}
        r = cafest.estimate(name, p.ref, p.rx, g, **kw)
        assert isinstance(r, cafest.Result) and np.isfinite(r.f_hat)
        assert COMMON_DIAGNOSTICS <= set(r.diagnostics), name
        assert set(r.diagnostics["stage_time"]) == STAGE_NAMES
        assert r.caf is None and r.tau_hat is None


def test_every_method_runs_in_unknown_delay_and_reports_the_diagnostics():
    m, delay = 600, 12
    ref = generate(SignalSpec(n=m), seed=2).ref_clean
    rx = np.zeros(delay + m + 20, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * 1234.4 * np.arange(rx.size) / 600e3)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    for name in cafest.list_methods():
        kw = {"order": 50} if name in ("capon-burg", "capon-sample", "music") else {}
        if name == "block-decim":
            kw = {"d": 4}
        r = cafest.estimate(name, ref, rx, g, lags=(0, 30), **kw)
        assert r.tau_hat == delay, name
        assert UNKNOWN_DELAY_DIAGNOSTICS <= set(r.diagnostics), name


def test_estimate_argument_names():
    import inspect

    assert list(inspect.signature(cafest.estimate).parameters)[:4] == ["method", "ref", "rx", "grid"]


def test_no_network_access_in_the_package():
    bad = ("urllib", "requests", "socket", "http.client", "httpx", "aiohttp", "ftplib", "smtplib")
    for f in (ROOT / "src" / "cafest").rglob("*.py"):
        text = f.read_text()
        for b in bad:
            assert f"import {b}" not in text and f"from {b}" not in text, (f, b)


def test_unknown_parameter_is_rejected_by_every_method():
    p = generate(SignalSpec(n=200, snr_db=20.0, shift=1000.0), seed=3)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    for name in cafest.list_methods():
        with pytest.raises(TypeError, match="no_such_parameter"):
            cafest.estimate(name, p.ref, p.rx, g, no_such_parameter=1)


@pytest.mark.parametrize(
    "ref_shape,rx_shape",
    [((2, 100), (2, 100)), ((2, 100), (100,)), ((100,), (2, 100)), ((100, 1), (100, 1)), ((), ())],
)
@pytest.mark.parametrize("lags", [None, (0, 5)])
def test_signals_that_are_not_one_dimensional_are_rejected_by_every_method(ref_shape, rx_shape, lags):
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    ref, rx = np.ones(ref_shape, complex), np.ones(rx_shape, complex)
    for name in cafest.list_methods():
        # the message names both shapes, so the offending input can be found
        with pytest.raises(ValueError, match="must be 1-D") as err:
            cafest.estimate(name, ref, rx, g, lags=lags)
        assert str(ref_shape) in str(err.value) and str(rx_shape) in str(err.value), name


def test_nested_lists_are_rejected_as_not_one_dimensional():
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    with pytest.raises(ValueError, match="must be 1-D"):
        cafest.estimate("czt", [[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], g)


@pytest.mark.parametrize(
    "method,lags",
    [
        ("fft-unpadded", None),
        ("fft-unpadded", (0, 3)),
        ("parabolic-interp", None),
        ("parabolic-interp", (0, 3)),
        ("three-bin-interp", None),
    ],
)
def test_band_between_two_fft_bins_gives_the_same_clear_error_in_every_unpadded_method(method, lags):
    n, fs = 1024, 600e3
    p = generate(SignalSpec(n=n, snr_db=20.0, shift=200.0, delay=0.0), seed=1)
    g = GridSpec(fs, 100.0, 300.0, 100.0)  # the bins are fs/n = 585.9 Hz apart: bin 0 is below f_min, bin 1 above f_max
    with pytest.raises(ValueError, match=r"no FFT bin inside \[f_min, f_max\]") as err:
        cafest.estimate(method, p.ref, p.rx, g, lags=lags)
    msg = str(err.value)
    assert f"[{g.f_min}, {g.f_max}] Hz" in msg
    assert str(fs / n) in msg

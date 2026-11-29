"""Public API: registry, estimate() with and without lags, package hygiene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core import api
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


NON_FINITE = [complex(np.nan, 0.0), complex(0.0, np.inf), complex(-np.inf, 0.0), complex(np.nan, np.inf)]


@pytest.mark.parametrize("bad", NON_FINITE)
@pytest.mark.parametrize("which", ["ref", "rx"])
@pytest.mark.parametrize("lags", [None, (0, 5)])
def test_nan_or_inf_in_a_signal_is_rejected_by_every_method_naming_the_signal_and_the_index(bad, which, lags):
    p = generate(SignalSpec(n=100, snr_db=20.0, shift=1000.0), seed=1)
    signals = {"ref": p.ref.copy(), "rx": p.rx.copy()}
    signals[which][7] = bad
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    for name in cafest.list_methods():
        with pytest.raises(ValueError, match=rf"{which} contains 1 non-finite value\(s\).*first at index 7"):
            cafest.estimate(name, signals["ref"], signals["rx"], g, lags=lags)


def test_the_message_counts_the_bad_values_and_gives_the_first_index():
    p = generate(SignalSpec(n=100, snr_db=20.0, shift=1000.0), seed=1)
    rx = p.rx.copy()
    rx[[3, 50, 99]] = [np.nan, np.inf, -np.inf]
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    with pytest.raises(ValueError, match=r"rx contains 3 non-finite value\(s\).*first at index 3"):
        cafest.estimate("czt", p.ref, rx, g)


def test_both_signals_bad_reports_ref_first_and_a_plain_list_is_checked_too():
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    bad = [1.0, 2.0, float("nan"), 4.0]
    with pytest.raises(ValueError, match=r"ref contains 1 non-finite.*index 2"):
        cafest.estimate("czt", bad, bad, g)


def test_a_finite_signal_whose_sum_overflows_is_not_rejected():
    # The check sums the array (a finite sum proves every element is finite); here the sum is inf although every
    # element is finite, which must fall back to the exact check and be accepted. ref is tiny so that the product
    # rx * conj(ref) stays finite.
    n = 200
    ref, rx = np.full(n, 1e-300, complex), np.full(n, 1e306, complex)
    with np.errstate(over="ignore"):
        assert not np.isfinite(rx.sum()) and np.all(np.isfinite(rx))
    r = cafest.estimate("fft-zeropad", ref, rx, GridSpec(600e3, 0.0, 1000.0, 100.0))
    assert np.isfinite(r.f_hat)


def test_registering_an_existing_name_is_rejected_and_leaves_the_method_unchanged():
    before = cafest.core.api.methods()["czt"]
    with pytest.raises(ValueError, match="'czt' registered twice"):
        api.register("czt", "duplicate")(lambda *args, **kwargs: None)
    assert cafest.core.api.methods()["czt"] is before


def test_a_method_without_lag_support_raises_not_implemented_only_when_lags_are_given(monkeypatch):
    monkeypatch.setattr(api, "_REGISTRY", dict(api._REGISTRY))  # the test method must not leak into other tests
    api.register("test-no-lags", "a method that cannot search lags")(
        lambda ref, rx, grid, *, stages: api.Result(f_hat=0.0, tau_hat=None)
    )
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    ones = np.ones(10, complex)
    assert cafest.estimate("test-no-lags", ones, ones, g).f_hat == 0.0
    with pytest.raises(NotImplementedError, match="'test-no-lags' does not support lags"):
        cafest.estimate("test-no-lags", ones, ones, g, lags=(0, 3))


ZERO_SIGNALS = {
    "complex zeros": lambda n: np.zeros(n, complex),
    "real zeros": lambda n: np.zeros(n),  # converted to complex128 by estimate
    "negative zeros": lambda n: np.full(n, complex(-0.0, -0.0)),
}


@pytest.mark.parametrize("kind", ZERO_SIGNALS)
@pytest.mark.parametrize("which", ["ref", "rx"])
@pytest.mark.parametrize("lags", [None, (0, 5)])
def test_an_all_zero_signal_is_rejected_by_every_method_naming_the_signal(kind, which, lags):
    p = generate(SignalSpec(n=100, snr_db=20.0, shift=1000.0), seed=1)
    signals = {"ref": p.ref, "rx": p.rx}
    signals[which] = ZERO_SIGNALS[kind](100)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    for name in cafest.list_methods():
        with pytest.raises(ValueError, match=rf"{which} is all zeros: the CAF is identically zero"):
            cafest.estimate(name, signals["ref"], signals["rx"], g, lags=lags)


def test_two_all_zero_signals_report_ref_and_non_finite_values_take_priority_over_zeros():
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    zeros = np.zeros(100, complex)
    with pytest.raises(ValueError, match="ref is all zeros"):
        cafest.estimate("czt", zeros, zeros, g)
    rx = zeros.copy()
    rx[3] = np.nan
    with pytest.raises(ValueError, match=r"rx contains 1 non-finite"):
        cafest.estimate("czt", zeros, rx, g)


@pytest.mark.parametrize("which", ["ref", "rx"])
@pytest.mark.parametrize("part", [1.0, 1j])
@pytest.mark.parametrize("where", [0, api._ZERO_CHECK_HEAD - 1, api._ZERO_CHECK_HEAD, -1])
def test_a_single_non_zero_sample_anywhere_is_enough_also_past_the_quick_look_at_the_start(which, part, where):
    # n is longer than the start that is looked at first, so the index _ZERO_CHECK_HEAD and the last one are found by
    # the scan of the whole signal; a purely imaginary sample counts as non-zero.
    n = api._ZERO_CHECK_HEAD + 50
    p = generate(SignalSpec(n=n, snr_db=20.0, shift=1000.0), seed=1)
    signals = {"ref": p.ref, "rx": p.rx}
    sparse = np.zeros(n, complex)
    sparse[where] = part
    signals[which] = sparse
    r = cafest.estimate("czt", signals["ref"], signals["rx"], GridSpec(600e3, 0.0, 3000.0, 100.0))
    assert np.isfinite(r.f_hat)


def test_an_empty_signal_is_not_reported_as_all_zeros():
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    empty = np.array([], complex)
    with pytest.raises(ValueError) as err:
        cafest.estimate("czt", empty, empty, g)
    assert "all zeros" not in str(err.value)

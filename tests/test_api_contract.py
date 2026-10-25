"""The API contract is frozen. A change of any schema element below must bump CONTRACT_VERSION and
tests/contract_v1.json."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "checks"))
import dump_contract  # noqa: E402


def test_contract_snapshot_is_unchanged():
    frozen = json.loads((ROOT / "tests" / "contract_v1.json").read_text())
    assert dump_contract.contract() == frozen


def test_registry_contents_and_implementation():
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
    library = {"fft-unpadded", "fft-zeropad", "czt"}
    for name, info in m.items():
        assert info.implementation in ("library", "package"), name
        assert (info.implementation == "library") == (name in library), name


def test_every_method_runs_in_mode_a_and_reports_the_frozen_diagnostics():
    p = generate(SignalSpec(n=1000, snr_db=20.0, shift=1234.4, delay=0.3), seed=1)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    frozen = json.loads((ROOT / "tests" / "contract_v1.json").read_text())
    for name in cafest.list_methods():
        kw = {"order": 50} if name in ("capon-burg", "capon-sample", "music") else {}
        r = cafest.estimate(name, p.ref, p.rx, g, **kw)
        assert isinstance(r, cafest.Result) and np.isfinite(r.f_hat)
        assert set(frozen["diagnostics_common_keys"]) <= set(r.diagnostics), name
        assert set(r.diagnostics["stage_time"]) == set(frozen["stage_names"])
        assert set(r.diagnostics["backend_counts"]) == set(frozen["counter_keys"])
        assert r.caf is None and r.tau_hat is None


def test_every_method_runs_in_mode_b_and_reports_the_frozen_diagnostics():
    m, delay = 600, 12
    ref = generate(SignalSpec(n=m), seed=2).ref_clean
    rx = np.zeros(delay + m + 20, complex)
    rx[delay : delay + m] = ref
    rx *= np.exp(2j * np.pi * 1234.4 * np.arange(rx.size) / 600e3)
    g = GridSpec(600e3, 0.0, 3000.0, 100.0)
    frozen = json.loads((ROOT / "tests" / "contract_v1.json").read_text())
    for name in cafest.list_methods():
        kw = {"order": 50} if name in ("capon-burg", "capon-sample", "music") else {}
        if name == "block-decim":
            kw = {"d": 4}
        r = cafest.estimate(name, ref, rx, g, mode="B", lags=(0, 30), **kw)
        assert r.tau_hat == delay, name
        assert set(frozen["diagnostics_mode_b_keys"]) <= set(r.diagnostics), name


def test_estimate_signature_is_frozen():
    import inspect

    assert list(inspect.signature(cafest.estimate).parameters)[:4] == ["method", "s1", "s2", "grid"]


def test_run_metadata_contains_what_part_2_must_record():
    md = cafest.run_metadata({"series": "x"})
    for k in (
        "contract_version",
        "build",
        "python",
        "numpy",
        "scipy",
        "chip",
        "backend",
        "VECLIB_MAXIMUM_THREADS",
        "git_commit",
        "series",
    ):
        assert k in md
    assert (
        md["build"]["native_release"] is True
        and md["build"]["machine"] == platform.machine()
        and md["contract_version"] == "1.0"
    )
    assert md["backend"]["dtype"] == "complex128"


def test_no_network_access_in_the_package():
    bad = ("urllib", "requests", "socket", "http.client", "httpx", "aiohttp", "ftplib", "smtplib")
    for f in (ROOT / "src" / "cafest").rglob("*.py"):
        text = f.read_text()
        for b in bad:
            assert f"import {b}" not in text and f"from {b}" not in text, (f, b)


def test_dependencies_are_pinned_in_the_lock_file():
    lock = (ROOT / "uv.lock").read_text()
    for pkg in ("numpy", "scipy", "pybind11", "pyyaml", "scikit-build-core", "pyperf", "spectrum"):
        assert f'name = "{pkg}"' in lock, pkg

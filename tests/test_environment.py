"""Platform / toolchain sanity (macOS, Linux, Windows; Intel and ARM)."""

from __future__ import annotations

import platform
from pathlib import Path

import scipy.signal

ROOT = Path(__file__).resolve().parents[1]


def test_python_for_a_supported_machine():
    # The package is pure Python, so any common CPU architecture works on every OS, Intel Macs included.
    assert platform.machine().lower() in {"x86_64", "amd64", "aarch64", "arm64"}


def test_scipy_primitives_present():
    assert hasattr(scipy.signal, "czt") and hasattr(scipy.signal, "oaconvolve")

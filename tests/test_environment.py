"""Platform / toolchain sanity (macOS arm64, Linux, Windows)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import scipy.signal

ROOT = Path(__file__).resolve().parents[1]


def test_native_python_for_a_supported_machine():
    if sys.platform == "darwin":
        assert platform.machine() == "arm64"
    else:
        assert platform.machine().lower() in {"x86_64", "amd64", "aarch64", "arm64"}


def test_scipy_primitives_present():
    assert hasattr(scipy.signal, "czt") and hasattr(scipy.signal, "oaconvolve")

"""Platform / toolchain / backend sanity (macOS arm64, Linux, Windows; CPU only)."""

from __future__ import annotations

import platform
import re
import sys
from pathlib import Path

import numpy as np
import scipy.signal

ROOT = Path(__file__).resolve().parents[1]


def test_native_python_for_a_supported_machine():
    if sys.platform == "darwin":
        assert platform.machine() == "arm64"
    else:
        assert platform.machine().lower() in {"x86_64", "amd64", "aarch64", "arm64"}


def test_scipy_primitives_present():
    assert hasattr(scipy.signal, "czt") and hasattr(scipy.signal, "oaconvolve")


def test_backend_defaults():
    from cafest.core import backend

    assert backend.DTYPE == np.complex128
    assert backend.SVD_DRIVER == "gesvd"
    assert backend.fast_len(600_000) == 600_000  # grid-defining lengths stay exact


def test_no_gpu_in_build_config():
    for name in ("pyproject.toml",):
        text = (ROOT / name).read_text().lower()
        assert not re.search(r"cuda|cufft|thrust|\bgpu\b", text), name
    assert not (ROOT / "build").exists() or not list((ROOT / "build").rglob("*cufft*"))

"""Build / install metadata recorded with every benchmark run (timing runs require a Release, non-editable install)."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path

CONTRACT_VERSION = "1.0"


def build_info() -> dict:
    """How the package was built and installed (editable or not, Release or not, C++ standard)."""
    import cafest
    from cafest import _bank, _probe

    editable = False
    try:
        dist = metadata.distribution("cafest")
        raw = dist.read_text("direct_url.json")
        if raw:
            editable = bool(json.loads(raw).get("dir_info", {}).get("editable", False))
    except metadata.PackageNotFoundError:
        pass
    pkg_file = Path(cafest.__file__).resolve()
    return {
        "version": cafest.__version__,
        "package_file": str(pkg_file),
        "native_file": str(Path(_bank.__file__).resolve()),
        "in_site_packages": "site-packages" in pkg_file.parts,
        "editable_install": editable,
        "native_release": bool(_probe.native_release()),
        "cplusplus": int(_probe.cplusplus()),
        "machine": platform.machine(),
    }


def run_metadata(extra: dict | None = None) -> dict:
    """Everything a benchmark run must record about the environment (store this dict with the results)."""
    import os
    import subprocess
    import sys

    import numpy as np

    from . import backend

    def sh(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    meta = {
        "contract_version": CONTRACT_VERSION,
        "build": build_info(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": backend.scipy_version(),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "p_cores": sh("sysctl", "-n", "hw.perflevel0.physicalcpu"),
        "e_cores": sh("sysctl", "-n", "hw.perflevel1.physicalcpu"),
        "macos": sh("sw_vers", "-productVersion"),
        "backend": {
            "workers": backend.config.workers,
            "svd_driver": backend.SVD_DRIVER,
            "solve_assume_a": backend.SOLVE_ASSUME_A,
            "dtype": backend.DTYPE.__name__,
        },
        "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "git_commit": sh("git", "rev-parse", "HEAD"),
    }
    if extra:
        meta.update(extra)
    return meta

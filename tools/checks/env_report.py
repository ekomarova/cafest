"""Print platform / toolchain / backend configuration. Run: python tools/checks/env_report.py"""

from __future__ import annotations

import os
import platform
import subprocess
import sys


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
    except OSError as e:
        return f"<{e}>"


def main() -> None:
    import numpy as np
    import scipy
    import scipy.signal

    from cafest.core import backend

    print("python", sys.version.replace("\n", " "))
    print("platform.machine()", platform.machine(), "|", platform.platform())
    print("chip", sh("sysctl", "-n", "machdep.cpu.brand_string"))
    print(
        "P-cores",
        sh("sysctl", "-n", "hw.perflevel0.physicalcpu"),
        "E-cores",
        sh("sysctl", "-n", "hw.perflevel1.physicalcpu"),
    )
    print("memsize", sh("sysctl", "-n", "hw.memsize"))
    print("macOS", sh("sw_vers", "-productVersion"), sh("sw_vers", "-buildVersion"))
    print("clang", sh("clang++", "--version").splitlines()[0])
    print("xcode", sh("xcodebuild", "-version").replace("\n", " "))
    print("uv", sh("uv", "--version"))
    print("numpy", np.__version__, "scipy", scipy.__version__)
    print("has czt", hasattr(scipy.signal, "czt"), "has oaconvolve", hasattr(scipy.signal, "oaconvolve"))
    print("VECLIB_MAXIMUM_THREADS", os.environ.get("VECLIB_MAXIMUM_THREADS"))
    print(
        "backend: workers",
        backend.config.workers,
        "svd driver",
        backend.SVD_DRIVER,
        "solve assume_a",
        backend.SOLVE_ASSUME_A,
        "dtype",
        backend.DTYPE.__name__,
    )
    from cafest import _probe

    print("native probe: __cplusplus", _probe.cplusplus(), "sizeof(complex<double>)", _probe.sizeof_complex())
    print("--- numpy.show_config ---")
    np.show_config()
    print("--- scipy.show_config ---")
    scipy.show_config()


if __name__ == "__main__":
    main()

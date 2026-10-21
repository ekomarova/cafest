"""Build / install metadata recorded with every benchmark run (part 2 requires Release + regular pip install)."""

from __future__ import annotations

import json
import platform
from importlib import metadata
from pathlib import Path


def build_info() -> dict:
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

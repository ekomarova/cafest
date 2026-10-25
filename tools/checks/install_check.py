"""Install check for timing runs: cafest must come from site-packages of a regular (non-editable) Release install."""

from __future__ import annotations

import json
import sys

import cafest

info = cafest.build_info()
print(json.dumps(info, indent=1))
problems = []
if not info["in_site_packages"]:
    problems.append("cafest is not imported from site-packages")
if info["editable_install"]:
    problems.append("editable install")
if not info["native_release"]:
    problems.append("native modules are not a Release build")
if info["machine"] != "arm64":
    problems.append("not arm64")
print("install check:", "OK" if not problems else "FAILED: " + "; ".join(problems))
sys.exit(1 if problems else 0)

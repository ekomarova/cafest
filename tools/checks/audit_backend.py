"""Backend audit: numerical primitives only through core/backend.py.

Rules (run: python tools/checks/audit_backend.py; also run by tests/test_backend_audit.py):
  Python (src/cafest except core/backend.py, and bench/ if present):
    * no import of scipy at all, of numpy.linalg or numpy.fft (also via `from numpy import linalg/fft`, `np.linalg.x`,
    `np.fft.x`);
    * no `@` / `@=` operator and no numpy matmul/dot/vdot/inner/tensordot/einsum/convolve/correlate;
    * no import of `legacy` (local-only reference code) or `reference` (test-only).
  Build: pyproject.toml mentions neither CUDA/GPU nor legacy.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FORBIDDEN_NUMPY_FUNCS = {"matmul", "dot", "vdot", "inner", "tensordot", "einsum", "convolve", "correlate"}
FORBIDDEN_NUMPY_PREFIXES = ("numpy.linalg", "numpy.fft")


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: Path, out: list[str]):
        self.path, self.out, self.alias = path, out, {}

    def add(self, node, msg):
        self.out.append(f"{self.path}:{getattr(node, 'lineno', 0)}: {msg}")

    def visit_Import(self, node):
        for a in node.names:
            full = a.name
            self.alias[a.asname or full.split(".")[0]] = full if a.asname else full.split(".")[0]
            self._check_module(node, full)

    def visit_ImportFrom(self, node):
        mod = node.module or ""
        for a in node.names:
            self.alias[a.asname or a.name] = f"{mod}.{a.name}"
            self._check_module(node, mod, a.name)

    def _check_module(self, node, mod, name=""):
        full = f"{mod}.{name}".strip(".")
        if mod.split(".")[0] == "scipy":
            self.add(node, f"direct scipy import {full!r} (allowed only in core/backend.py)")
        if full.startswith(FORBIDDEN_NUMPY_PREFIXES) or full in ("numpy.linalg", "numpy.fft"):
            self.add(node, f"direct import {full!r}")
        if mod.split(".")[0] in ("legacy", "reference") or full.split(".")[0] in ("legacy", "reference"):
            self.add(node, f"import of {full!r} is not allowed in the package")

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.MatMult):
            self.add(node, "'@' operator (use backend.matmul)")
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.MatMult):
            self.add(node, "'@=' operator")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        parts = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            root = self.alias.get(cur.id, cur.id)
            full = ".".join([root] + parts[::-1])
            if full.startswith(FORBIDDEN_NUMPY_PREFIXES):
                self.add(node, f"direct use of {full}")
            if (
                full.split(".")[0] == "numpy"
                and len(full.split(".")) == 2
                and full.split(".")[1] in FORBIDDEN_NUMPY_FUNCS
            ):
                self.add(node, f"numpy {full.split('.')[1]} (use backend.matmul / backend.oaconvolve)")
            if full.split(".")[0] == "scipy":
                self.add(node, f"direct use of {full}")
        self.generic_visit(node)


def audit_python(root: Path) -> list[str]:
    out: list[str] = []
    files = [p for p in (root / "src" / "cafest").rglob("*.py") if p.name != "backend.py" or p.parent.name != "core"]
    if (root / "bench").exists():
        files += list((root / "bench").rglob("*.py"))
    for p in sorted(files):
        tree = ast.parse(p.read_text(), filename=str(p))
        _Visitor(p.relative_to(root), out).visit(tree)
    return out


def audit_build(root: Path) -> list[str]:
    out: list[str] = []
    for name in ("pyproject.toml",):
        f = root / name
        if f.exists():
            for ln, line in enumerate(f.read_text().splitlines(), 1):
                if re.search(r"cuda|cufft|thrust|\bgpu\b|legacy", line, re.IGNORECASE):
                    out.append(f"{name}:{ln}: GPU/legacy mention: {line.strip()}")
    return out


def audit_all(root: Path) -> list[str]:
    return audit_python(root) + audit_build(root)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    bad = audit_all(root)
    print("\n".join(bad) if bad else "audit_backend: clean")
    sys.exit(1 if bad else 0)

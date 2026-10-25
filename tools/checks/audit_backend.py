"""Backend audit: numerical primitives only through core/backend.py; C++ stays elementwise and platform-neutral.

Rules (run: python tools/checks/audit_backend.py; also run by tests/test_backend_audit.py):
  Python (src/cafest except core/backend.py, and bench/ if present):
    * no import of scipy at all, of numpy.linalg or numpy.fft (also via `from numpy import linalg/fft`, `np.linalg.x`,
    `np.fft.x`);
    * no `@` / `@=` operator and no numpy matmul/dot/vdot/inner/tensordot/einsum/convolve/correlate;
    * no import of `legacy` (local-only reference code) or `reference` (test-only).
  C++ (src/cpp, comments stripped):
    * only pybind11 and standard-library includes (no Eigen, FFTW, BLAS/LAPACK, Accelerate, CUDA);
    * no identifiers fft/dft/svd/lapack/blas/gemm (no home-grown transforms or decompositions);
    * no platform macros (__APPLE__, __linux__, _WIN32, TARGET_OS_*, __arm64__ ...). NDEBUG is allowed.
  Build: CMakeLists.txt / CMakePresets.json / pyproject.toml mention neither CUDA/GPU nor legacy.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

FORBIDDEN_NUMPY_FUNCS = {"matmul", "dot", "vdot", "inner", "tensordot", "einsum", "convolve", "correlate"}
FORBIDDEN_NUMPY_PREFIXES = ("numpy.linalg", "numpy.fft")
STD_HEADER = re.compile(r"^(c?[a-z_0-9]+)$")  # <vector>, <cmath>, <complex>: no dot, no slash
CPP_BAD_IDENT = re.compile(r"\b\w*(fft|dft|svd|lapack|blas|gemm)\w*\b", re.IGNORECASE)
CPP_PLATFORM = re.compile(
    r"(__APPLE__|__linux__|_WIN32|__WIN32|TARGET_OS_|__arm64__|__aarch64__|__MACH__|__unix__|_MSC_VER)"
)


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


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def audit_cpp(root: Path) -> list[str]:
    out: list[str] = []
    for p in sorted((root / "src" / "cpp").glob("*")):
        if p.suffix not in (".cpp", ".h", ".hpp", ".cc"):
            continue
        for ln, line in enumerate(_strip_cpp_comments(p.read_text()).splitlines(), 1):
            m = re.match(r"\s*#\s*include\s*[<\"]([^>\"]+)[>\"]", line)
            if m:
                h = m.group(1)
                if not (h.startswith("pybind11/") or STD_HEADER.match(h)):
                    out.append(f"{p.relative_to(root)}:{ln}: include {h!r} is not pybind11 / standard library")
                continue
            if CPP_PLATFORM.search(line):
                out.append(f"{p.relative_to(root)}:{ln}: platform macro: {line.strip()}")
            m = CPP_BAD_IDENT.search(line)
            if m:
                out.append(
                    f"{p.relative_to(root)}:{ln}: forbidden identifier {m.group(0)!r} "
                    "(no transforms / decompositions in C++)"
                )
    return out


def audit_build(root: Path) -> list[str]:
    out: list[str] = []
    for name in ("CMakeLists.txt", "CMakePresets.json", "pyproject.toml"):
        f = root / name
        if f.exists():
            for ln, line in enumerate(f.read_text().splitlines(), 1):
                if re.search(r"cuda|cufft|thrust|\bgpu\b|legacy", line, re.IGNORECASE):
                    out.append(f"{name}:{ln}: GPU/legacy mention: {line.strip()}")
    return out


def audit_all(root: Path) -> list[str]:
    return audit_python(root) + audit_cpp(root) + audit_build(root)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    bad = audit_all(root)
    print("\n".join(bad) if bad else "audit_backend: clean")
    sys.exit(1 if bad else 0)

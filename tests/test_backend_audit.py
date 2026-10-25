"""Backend audit (static) and operation counters per method (dynamic)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "checks"))
import audit_backend as ab  # noqa: E402


# ---------------------------------------------------------------- static audit
def test_repository_is_clean():
    assert ab.audit_all(ROOT) == []


def _tree(tmp_path, py=None, cpp=None, cmake=None):
    (tmp_path / "src" / "cafest" / "methods").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src" / "cpp").mkdir(parents=True, exist_ok=True)
    (tmp_path / "src" / "cafest" / "methods" / "bad.py").write_text(py or "x = 1\n")
    (tmp_path / "src" / "cpp" / "bad.cpp").write_text(cpp or "#include <vector>\n")
    (tmp_path / "CMakeLists.txt").write_text(cmake or "project(x)\n")
    return tmp_path


@pytest.mark.parametrize(
    "src",
    [
        "import numpy.linalg\n",
        "from numpy import linalg\n",
        "from numpy.fft import fft\n",
        "import numpy as np\nnp.fft.fft([1])\n",
        "import numpy as np\ny = np.linalg.solve(a, b)\n",
        "import scipy.fft\n",
        "from scipy import signal\n",
        "import scipy.linalg as sl\n",
        "a = b @ c\n",
        "a @= b\n",
        "import numpy as np\nnp.matmul(a, b)\n",
        "import numpy as np\nnp.dot(a, b)\n",
        "import numpy as np\nnp.convolve(a, b)\n",
        "from numpy import dot\nimport numpy as np\nnp.einsum('ij,jk', a, b)\n",
        "import legacy.cpu\n",
        "from reference.direct import caf_direct\n",
    ],
)
def test_python_violations_are_detected(tmp_path, src):
    assert ab.audit_python(_tree(tmp_path, py=src)), src


def test_backend_module_itself_is_exempt_and_clean_code_passes(tmp_path):
    t = _tree(tmp_path, py="import numpy as np\ny = np.abs(np.array([1.0])) * 2\n")
    (t / "src" / "cafest" / "core").mkdir()
    (t / "src" / "cafest" / "core" / "backend.py").write_text("import scipy.fft\nimport numpy.linalg\nx = a @ b\n")
    assert ab.audit_python(t) == []


@pytest.mark.parametrize(
    "src",
    [
        "#include <Eigen/Dense>\n",
        "#include <fftw3.h>\n",
        "#include <Accelerate/Accelerate.h>\n",
        "#include <cblas.h>\n",
        "#include <cufft.h>\n",
        "#ifdef __APPLE__\nint x;\n#endif\n",
        "#if defined(_WIN32)\nint x;\n#endif\n",
        "void my_fft(double* x) {}\n",
        "int svd_step() { return 0; }\n",
        "void zgemm_call() {}\n",
    ],
)
def test_cpp_violations_are_detected(tmp_path, src):
    assert ab.audit_cpp(_tree(tmp_path, cpp=src)), src


def test_cpp_comments_and_ndebug_are_allowed(tmp_path):
    src = (
        "// FFT stays in Python, __APPLE__ not used\n/* svd */\n#include <cmath>\n#include <pybind11/numpy.h>\n"
        "#ifdef NDEBUG\nint a;\n#endif\n"
    )
    assert ab.audit_cpp(_tree(tmp_path, cpp=src)) == []


def test_build_files_must_not_mention_gpu_or_legacy(tmp_path):
    assert ab.audit_build(_tree(tmp_path, cmake="find_package(CUDA)\n"))
    assert ab.audit_build(_tree(tmp_path, cmake="add_subdirectory(legacy/cpu)\n"))
    assert ab.audit_build(_tree(tmp_path, cmake="project(x)\n")) == []


# ---------------------------------------------------------------- dynamic counters
FS = 600e3
N = 1000
G = GridSpec(FS, 0.0, 2000.0, 100.0)  # F = 21 frequencies


def _pair():
    return generate(SignalSpec(n=N, snr_db=15.0, shift=1234.4, delay=0.3), seed=2)


def _counts(method, mode="A", **kw):
    p = _pair()
    if mode == "A":
        r = cafest.estimate(method, p.ref, p.rx, G, **kw)
    else:
        r = cafest.estimate(method, p.ref, p.rx, G, mode="B", lags=(0, 4), **kw)
    return r.diagnostics["backend_counts"], r.diagnostics


def _rows(c, direction):
    return sum(b for n, b, d in c["fft_lengths"] if d == direction)


@pytest.mark.parametrize(
    "method,kw,expected",
    [
        ("fft-zeropad", {}, dict(fft_calls=1)),
        ("czt", {}, dict(czt_calls=1, fft_calls=0)),
        ("fft-unpadded", {"k": 4}, dict(fft_calls=1)),
        ("parabolic-interp", {"base": "fft-unpadded"}, dict(fft_calls=1)),
        ("parabolic-interp", {"base": "fft-zeropad"}, dict(fft_calls=1)),
        ("parabolic-interp", {"base": "czt"}, dict(czt_calls=1, fft_calls=0)),
        ("three-bin-interp", {"variant": "candan"}, dict(fft_calls=1)),
        ("block-decim", {"d": 4}, dict(fft_calls=1)),
        ("hierarchical", {}, dict(fft_calls=1, czt_calls=1)),  # coarse fft-unpadded FFT + fine CZT
        (
            "capon-burg",
            {},
            dict(fft_calls=1, svd_calls=0, solve_calls=0, matmul_calls=1),
        ),  # coarse FFT; Burg form: one matmul
        ("capon-sample", {}, dict(fft_calls=3, solve_calls=1, matmul_calls=0)),  # coarse + acm (fft, ifft); one solve
        ("music", {}, dict(fft_calls=3, svd_calls=1, matmul_calls=1, eigh_calls=0)),
        ("music", {"driver": "eigh"}, dict(fft_calls=3, svd_calls=0, eigh_calls=1, matmul_calls=1)),
    ],
)
def test_counts_mode_a(method, kw, expected):
    c, _ = _counts(method, **kw)
    for k, v in expected.items():
        assert c[k] == v, (method, k, c)


def test_fft_zeropad_fft_length_is_the_grid_length_and_fft_unpadded_has_no_padding():
    c, _ = _counts("fft-zeropad")
    assert c["fft_lengths"] == [(G.nfft, 1, "fwd")]
    c, _ = _counts("fft-unpadded", k=4)
    assert c["fft_lengths"] == [(N // 4, 1, "fwd")]


def test_filterbank_overlap_save_counts_follow_the_plan():
    c, d = _counts("filterbank-overlap-save", c=2)
    nf, blocks, fc = G.n_points, d["n_blocks"], d["filters_per_chunk"]
    assert _rows(c, "fwd") == blocks + nf  # section spectra once + one forward FFT per filter
    assert _rows(c, "inv") == nf * blocks  # one inverse FFT per (filter, block)
    chunks = -(-nf // fc)
    assert c["fft_calls"] == 1 + chunks * (
        1 + blocks
    )  # batched calls: sections; per chunk: bank + one inverse per block
    assert c["oaconv_calls"] == 0 and c["svd_calls"] == 0


def test_filterbank_scipy_uses_oaconvolve_only():
    c, _ = _counts("filterbank-scipy")
    assert c["oaconv_calls"] >= 1 and c["fft_calls"] == 0


def test_counts_mode_b():
    nlags = 5
    c, _ = _counts("fft-zeropad", mode="B")
    assert _rows(c, "fwd") == nlags and all(n == G.nfft for n, _, _ in c["fft_lengths"])
    c, _ = _counts("czt", mode="B")
    assert c["czt_calls"] >= 1 and c["fft_calls"] == 0
    c, d = _counts("block-decim", mode="B", d=4)
    assert c["matmul_calls"] >= 4 and _rows(c, "fwd") == nlags  # one product per offset rho, one FFT row per lag
    c, d = _counts("hierarchical", mode="B")
    assert d["two_stage"] and c["czt_calls"] == 1


def test_counters_reset_between_calls():
    a, _ = _counts("fft-zeropad")
    b, _ = _counts("fft-zeropad")
    assert a == b


def test_svd_and_eigh_paths_give_the_same_noise_projector_through_the_api_diagnostics():
    p = generate(SignalSpec(n=4000, snr_db=20.0, shift=500.0), seed=9)
    a = cafest.estimate("music", p.ref, p.rx, GridSpec(FS, 0.0, 2000.0, 100.0), driver="svd", keep_caf=True)
    b = cafest.estimate("music", p.ref, p.rx, GridSpec(FS, 0.0, 2000.0, 100.0), driver="eigh", keep_caf=True)
    sa, sb = np.abs(a.caf), np.abs(b.caf)
    np.testing.assert_allclose(sa / sa.max(), sb / sb.max(), rtol=1e-6)  # same pseudo-spectrum => same projector

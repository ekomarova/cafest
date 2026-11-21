"""Time and stage profile of every registered method on signals passed in as arrays: profile(ref, rx, grid).

How to run, the parameters and the output: README.md in this folder.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.fft
from numpy.typing import ArrayLike

import cafest
from cafest import GridSpec, filter_bank

# Next to this script, so the default does not depend on the folder Python is started from; ignored by git.
DEFAULT_OUT = Path(__file__).resolve().parent / "logs" / "profile.json"

# Extra parameter sets for methods whose cost depends on a parameter; every other method runs once with defaults.
VARIANTS: dict[str, list[dict]] = {
    "fft-unpadded": [{"k": 1}, {"k": 32}],
    "filterbank-overlap-save": [{"c": 2}, {"c": 8}],
}


def check_grid(grid: GridSpec) -> None:
    """Raise ValueError (with the values) for a grid that no method could use, instead of skipping every method."""
    if grid.fs <= 0 or grid.df <= 0:
        raise ValueError(f"fs and df must be positive, got fs={grid.fs}, df={grid.df}")
    if not grid.f_min < grid.f_max:
        raise ValueError(f"f_min must be below f_max, got f_min={grid.f_min}, f_max={grid.f_max}")
    if grid.n_points < 2:  # also raises ValueError when (f_max - f_min)/df is not an integer
        raise ValueError(f"the grid needs at least 2 points, got {grid}")


def check_signals(ref: ArrayLike, rx: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """`ref` and `rx` as 1-D complex128 C-contiguous arrays of equal length; raises ValueError (with the values).

    The conversion is done here once, so it is not counted in the time of every estimate() call.
    """
    ref_a, rx_a = (np.ascontiguousarray(x, dtype=np.complex128) for x in (ref, rx))
    if ref_a.ndim != 1 or rx_a.ndim != 1:
        raise ValueError(f"ref and rx must be 1-D, got shapes {ref_a.shape} and {rx_a.shape}")
    if ref_a.shape != rx_a.shape:
        raise ValueError(f"ref and rx must have equal length, got {ref_a.shape[0]} and {rx_a.shape[0]}")
    if ref_a.shape[0] < 2:
        raise ValueError(f"the signals need at least 2 samples, got {ref_a.shape[0]}")
    if not (np.isfinite(ref_a).all() and np.isfinite(rx_a).all()):
        raise ValueError("ref or rx contains NaN or infinity")
    return ref_a, rx_a


def cases() -> list[tuple[str, str, dict]]:
    """(label, method, params) for every registered method, in registry order."""
    out = []
    for method in cafest.list_methods():
        for params in VARIANTS.get(method, [{}]):
            label = method + "".join(f" {k}={v}" for k, v in params.items())
            out.append((label, method, params))
    return out


def run(
    method: str, ref: np.ndarray, rx: np.ndarray, grid: GridSpec, reps: int = 3, **params
) -> tuple[float, dict, dict]:
    """Best of `reps` calls after one warm-up call: (total seconds, seconds per stage, diagnostics of that call)."""
    cafest.estimate(method, ref, rx, grid, **params)
    best = None
    for _ in range(reps):
        r = cafest.estimate(method, ref, rx, grid, **params)
        st = r.diagnostics["stage_time"]
        tot = sum(st.values())
        if best is None or tot < best[0]:
            best = (tot, st, r.diagnostics)
    return best


LABEL_WIDTH = 30
STAGES = ("pre", "fft", "mid", "post")
# Column titles of the printed table; the JSON keeps the stage names of cafest (pre, fft, mid, post).
TITLES = {"total": "total", "pre": "prepare", "fft": "fft", "mid": "core", "post": "peak"}
LEGEND = """\
total     one estimate() call, the sum of the four stages below
prepare   everything before the FFT (for the filter banks: building the filters)
fft       the FFTs, or the convolution of the filter banks
core      the main step of the method between the FFT and the peak search: multiplying spectra (filter banks),
          the matrix product (block-decim), the pseudo-spectrum from the autocorrelation matrix (capon-*, music)
peak      peak search and refinement
order     matrix order of capon-* and music
fine pts  points of the fine grid of capon-*, music and hierarchical"""


def table_header(n: int) -> str:
    """Heading of the printed table for signal length `n`: the times are in milliseconds."""
    cols = "".join(f"{TITLES[c]:>10s}" for c in ("total", *STAGES)) + f"{'order':>8s}{'fine pts':>10s}"
    return f"\nN = {n} samples, times in ms\n{'method':{LABEL_WIDTH}s}{cols}\n{'-' * (LABEL_WIDTH + 60)}"


def table_row(label: str, total_s: float, stage_s: dict, extra: dict) -> str:
    """One line of the printed table; `order` and `fine pts` are blank where the method has none."""
    times = "".join(f"{v * 1e3:10.3f}" for v in (total_s, *(stage_s[k] for k in STAGES)))
    return f"{label:{LABEL_WIDTH}s}{times}{extra.get('order', ''):>8}{extra.get('n_fine', ''):>10}"


def profile(
    ref: ArrayLike,
    rx: ArrayLike,
    grid: GridSpec,
    *,
    ns: tuple[int, ...] | None = None,
    reps: int = 3,
    workers: int = 1,
    out_path: str | Path | None = DEFAULT_OUT,
    verbose: bool = True,
) -> dict:
    """Time every registered method on `ref` and `rx`, in total and per stage (seconds); details in README.md.

    `grid` is a `GridSpec` (Hz, both ends included; `grid.fs` is the sampling rate of the signals). `ns`: use only the
    first n samples, for every n in it (default: the whole signal). `reps`: timed calls per method, the fastest is
    kept. `workers`: threads of scipy.fft. `out_path`: JSON file for the result (None: no file). `verbose`: print the
    table. Returns the dict that is written to `out_path`. Raises ValueError (with the values) for signals, grid or
    `ns` that cannot be used.
    """
    ref_a, rx_a = check_signals(ref, rx)
    check_grid(grid)
    ns = tuple(ns) if ns else (ref_a.shape[0],)
    bad = [n for n in ns if not 2 <= n <= ref_a.shape[0]]
    if bad:
        raise ValueError(f"signal lengths must be between 2 and the signal length {ref_a.shape[0]}, got {bad}")

    def say(text: str) -> None:
        if verbose:
            print(text)

    blas = os.environ.get("VECLIB_MAXIMUM_THREADS") or os.environ.get("OMP_NUM_THREADS")
    out: dict = {
        "signal_length": ref_a.shape[0],
        "grid": {"fs": grid.fs, "f_min": grid.f_min, "f_max": grid.f_max, "df": grid.df},
        "workers": workers,
        "blas_threads_env": blas,
    }
    out["rows"] = rows = []
    say(f"{grid}, signal length {ref_a.shape[0]}, fft workers {workers}, BLAS threads env {blas}")
    say(LEGEND)
    with scipy.fft.set_workers(workers):
        for n in ns:
            r_n, x_n = np.ascontiguousarray(ref_a[:n]), np.ascontiguousarray(rx_a[:n])
            say(table_header(n))
            for label, method, params in cases():
                row = {"n": n, "method": method, "params": params}
                try:
                    tot, st, diag = run(method, r_n, x_n, grid, reps=reps, **params)
                except (ValueError, NotImplementedError) as e:
                    # A method that cannot use this grid or N is reported, not fatal.
                    rows.append({**row, "skipped": str(e)})
                    say(f"{label:{LABEL_WIDTH}s}  skipped: {e}")
                    continue
                extra = {k: diag[k] for k in ("order", "n_fine") if k in diag}
                rows.append({**row, "total_s": tot, **{k: round(v, 6) for k, v in st.items()}, **extra})
                say(table_row(label, tot, st, extra))
        # micro-profile of the elementwise pieces, at the largest N
        say("")
        n = max(ns)
        f = grid.freqs()
        t0 = time.perf_counter()
        filter_bank.bank(np.ascontiguousarray(ref_a[:n]), f, grid.fs)
        t_bank = time.perf_counter() - t0
        ns_per_element = t_bank / len(f) / n * 1e9
        say(f"bank build {len(f)} filters x {n}: {t_bank * 1e3:.1f} ms -> {ns_per_element:.1f} ns per element")
        out["bank_ns_per_element"] = ns_per_element
        a = np.random.default_rng(0).standard_normal(10**7) + 1j * np.random.default_rng(1).standard_normal(10**7)
        t0 = time.perf_counter()
        np.argmax(np.abs(a))
        t_abs = time.perf_counter() - t0
        say(f"abs+argmax 1e7 complex: {t_abs * 1e3:.1f} ms")
        out["abs_argmax_1e7_ms"] = t_abs * 1e3
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            json.dump(out, fh, indent=1)
    return out

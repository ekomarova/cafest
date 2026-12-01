"""Figures for the README: the CAF peak sampled by the unpadded FFT, and the estimates at several noise levels.

python tools/docs/plot_readme_figure.py docs/img   (the README example; needs matplotlib, not a dependency; ~2.5 min)

For any other pair of signals call the functions from Python (see their docstrings):

    from plot_readme_figure import plot_caf_peak, plot_estimates
    plot_caf_peak(ref, rx, grid, Path("caf_peak.png"), shift=5.0037e6)
    plot_estimates(ref, rx, grid, Path("method_estimates.png"), shift=5.0037e6, halfwidth=200e3)
"""

from __future__ import annotations

import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from numpy.typing import ArrayLike

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

# The README example: its signals are the default of both functions (see main)
SHIFT_HZ = 2345.6
FS = 600e3
SNR_DB = 10.0
EXAMPLE_SEED = 1
# A narrow band keeps the filter banks fast; every method finds the same peak as on the 0..10 kHz grid of the example
EXAMPLE_GRID = GridSpec(fs=FS, f_min=2000.0, f_max=2700.0, df=1.0)

# Colours: categorical slots of the reference palette (light surface), ink and surface tokens
BLUE, ORANGE = "#257de0", "#f47230"
GREEN, YELLOW = "#008a17", "#f2a600"  # slots 6 and 4
MAROON = "#7b1e2b"  # a dark shade of slot 8: it stays apart from the orange next to it
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# The grid of the second figure is fainter than the data; there are no vertical lines: a method is a column of points
FINE_GRID = "#f0f0f0"

# Rows of the second figure, in the order of the README table
METHODS = (
    "fft-zeropad",
    "czt",
    "filterbank-overlap-save",
    "filterbank-scipy",
    "block-decim",
    "fft-unpadded",
    "parabolic-interp",
    "three-bin-interp",
    "hierarchical",
    "dtft-newton",
    "capon-burg",
    "capon-sample",
    "music",
)
# Noise conditions of the second figure: (name, SNR in dB, colour). The high noise is a range with a step of 5 dB; the
# colours go from green (low noise) through yellow and orange to maroon (the most noise). A condition also keeps its
# place on the axis of a method (low noise at the top, ...), so the colour is not the only mark
CONDITIONS = (
    ("low noise", SNR_DB, GREEN),
    ("high noise", -25.0, YELLOW),
    ("high noise", -30.0, ORANGE),
    ("high noise", -35.0, MAROON),
)
# All markers have one size; markers of one method that overlap are nested (a larger one behind a smaller one), so
# that the border of every marker stays visible
BASE_SIZE, SIZE_STEP = 6.0, 2.5  # marker sizes in points
OVERLAP = 0.006  # two points of one method closer than this part of the axis (a fourth of a marker) are in one place
# parabolic-interp is meant for a fine spectrum: on the unpadded FFT its parabola sits on the edges of the main lobe
METHOD_PARAMS: Mapping[str, Mapping[str, Any]] = {"parabolic-interp": {"base": "czt"}}
CURVE_POINTS_PER_BIN = 120  # the fine CAF curve of the first figure


def _new_axes(figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """A figure with the common style: one flat surface, no top, right and left spines."""
    fig, ax = plt.subplots(figsize=figsize, dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def _hz_text(value: float) -> str:
    """A frequency with a unit: 60 Hz, 600 kHz, 250 MHz."""
    for unit, scale in (("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3)):
        if abs(value) >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} Hz"


def _as_signals(ref: ArrayLike, rx: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The two signals as complex128 arrays."""
    return np.asarray(ref, dtype=np.complex128), np.asarray(rx, dtype=np.complex128)


def plot_caf_peak(ref: ArrayLike, rx: ArrayLike, grid: GridSpec, out_path: Path, *, shift: float | None = None) -> None:
    """|CAF| of a pair near its peak, and its values at the bins of the unpadded FFT.

    `ref` and `rx` are any two signals of equal length with a known delay; `grid` gives the sampling rate and the band
    in which the strongest bin is searched. The window is six bins wide, centred on that bin. `shift` (Hz), if known,
    is drawn as a line.
    """
    ref, rx = _as_signals(ref, rx)
    bin_hz = grid.fs / ref.shape[0]
    coarse_hat = cafest.estimate("fft-unpadded", ref, rx, grid).f_hat
    lo = coarse_hat - 3 * bin_hz
    hi = lo + 6 * bin_hz
    step = bin_hz / CURVE_POINTS_PER_BIN
    # The CAF at the FFT bin frequencies is the unpadded FFT itself, so a czt on the bin grid shows its values
    curve_grid = GridSpec(grid.fs, lo, lo + 6 * CURVE_POINTS_PER_BIN * step, step)
    curve = cafest.estimate("czt", ref, rx, curve_grid, keep_caf=True).caf
    bins = cafest.estimate("czt", ref, rx, GridSpec(grid.fs, lo, hi, bin_hz), keep_caf=True).caf
    scale = np.abs(curve).max()
    f_curve = lo + step * np.arange(6 * CURVE_POINTS_PER_BIN + 1)
    f_bins = lo + bin_hz * np.arange(7)
    top = int(np.abs(f_bins - coarse_hat).argmin())

    fig, ax = _new_axes((6.4, 3.9))
    ax.plot(
        f_curve,
        np.abs(curve) / scale,
        color=BLUE,
        lw=1.8,
        solid_capstyle="round",
        label=f"CAF, drawn every {_hz_text(step)}",
    )
    ax.plot(
        f_bins,
        np.abs(bins) / scale,
        "o",
        color=ORANGE,
        ms=7,
        mec=SURFACE,
        mew=1.4,
        label=(
            f"FFT without padding: one value per {_hz_text(bin_hz)} "
            f"(fs/N = {_hz_text(grid.fs)} / {ref.shape[0]} samples)"
        ),
    )
    if shift is not None and lo <= shift <= hi:
        ax.vlines(shift, 0.0, 1.08, color=INK_2, lw=1.0)
        ax.annotate(
            f"true shift {shift:g} Hz",
            (shift, 1.08),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.annotate(
        f"fft-unpadded: {coarse_hat:g} Hz",
        (f_bins[top], np.abs(bins)[top] / scale),
        xytext=(lo + bin_hz, 0.9),
        textcoords="data",
        ha="left",
        va="center",
        fontsize=8,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8, "shrinkA": 0, "shrinkB": 5},
    )
    ax.set_xlim(lo - 0.25 * bin_hz, hi + 0.25 * bin_hz)  # room for the end markers
    ax.set_ylim(0.0, 1.14)
    ax.set_xticks(f_bins)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.set_xlabel("frequency, Hz", color=INK_2, fontsize=8)
    ax.set_ylabel("|CAF| relative to its peak", color=INK_2, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE)
    print(f"{out_path}: fft-unpadded {coarse_hat}")


def _row_label(name: str, method_params: Mapping[str, Mapping[str, Any]]) -> str:
    """The method name, with the non-default parameters it was run with."""
    params = method_params.get(name)
    return f"{name} ({', '.join(f'{key}={value}' for key, value in params.items())})" if params else name


def _noisy(rx: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """`rx` plus complex white Gaussian noise; SNR = the mean power of `rx` over the noise power."""
    rng = np.random.default_rng(seed)
    variance = float(np.mean(np.abs(rx) ** 2)) / 10.0 ** (snr_db / 10.0)
    noise = rng.standard_normal(rx.shape) + 1j * rng.standard_normal(rx.shape)
    return rx + noise * np.sqrt(variance / 2.0)


def _overlapping(points: list[tuple[int, float, str]], gap: float) -> list[list[tuple[int, float, str]]]:
    """Group points (condition, y, marker) so that neighbours within `gap` of each other (in y) share a group."""
    groups: list[list[tuple[int, float, str]]] = []
    for point in sorted(points, key=lambda p: p[1]):
        if groups and point[1] - groups[-1][-1][1] <= gap:
            groups[-1].append(point)
        else:
            groups.append([point])
    return groups


def _estimates(
    ref: np.ndarray,
    rx: np.ndarray,
    grid: GridSpec,
    snr_db: float,
    seeds: range,
    method_params: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[float]]:
    """The estimate in Hz of every method for `rx` with noise at `snr_db`, one value per noise seed."""
    estimates: dict[str, list[float]] = {name: [] for name in METHODS}
    for seed in seeds:
        noisy = _noisy(rx, snr_db, seed)
        for name in METHODS:
            estimates[name].append(cafest.estimate(name, ref, noisy, grid, **method_params.get(name, {})).f_hat)
    return estimates


def plot_estimates(
    ref: ArrayLike,
    rx: ArrayLike,
    grid: GridSpec,
    out_path: Path,
    *,
    shift: float | None = None,
    center: float | None = None,
    halfwidth: float = 10.0,
    conditions: Sequence[tuple[str, float, str]] = CONDITIONS,
    runs: int = 20,
    method_params: Mapping[str, Mapping[str, Any]] = METHOD_PARAMS,
) -> None:
    """The typical estimate (the median of several runs) of every method on its own vertical axis, per noise level.

    `ref` and `rx` are any two signals of equal length with a known delay, taken as noise-free: for every condition
    (name, SNR in dB, colour) white Gaussian noise at that SNR is added to `rx`, `runs` times with different noise, and
    all methods are run on `grid` (`method_params` gives the extra keyword arguments of a method). The vertical axis
    shows `center` +- `halfwidth` Hz (default: `shift`, else the coarse estimate of the pair); an estimate beyond it is
    a triangle on the edge. `shift` (Hz), if known, is drawn as a line. Markers of one method that overlap are
    nested, so that their borders stay visible.
    """
    if set(METHODS) != set(cafest.list_methods()):
        raise ValueError(
            f"METHODS and cafest.list_methods() differ in {sorted(set(METHODS) ^ set(cafest.list_methods()))}"
        )
    if not conditions:
        raise ValueError("at least one noise condition is needed")
    ref, rx = _as_signals(ref, rx)
    if center is None:
        center = shift if shift is not None else cafest.estimate("fft-unpadded", ref, rx, grid).f_hat
    lo, hi = center - halfwidth, center + halfwidth
    col_x = {name: float(i) for i, name in enumerate(METHODS)}
    x_end = len(METHODS) - 0.5

    fig, ax = _new_axes((6.4, 5.8))
    if shift is not None and lo <= shift <= hi:
        ax.hlines(shift, -0.5, x_end, color=INK_2, lw=1.0, zorder=1)
        ax.annotate(
            f"true shift {shift:g} Hz",
            (x_end, shift),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=INK,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},  # the plate hides the axes behind the text
            zorder=5,
        )
    handles = []
    points: dict[str, list[tuple[int, float, str]]] = {method: [] for method in METHODS}  # (condition, y, marker)
    for index, (name, snr_db, color) in enumerate(conditions):
        seeds = range(1 + 100 * index, 1 + 100 * index + runs)  # independent noise per condition
        for method, values in _estimates(ref, rx, grid, snr_db, seeds, method_params).items():
            f = statistics.median_low(values)  # a real estimate of one run: a grid method stays on its nodes
            # An estimate beyond the axis is a triangle on the edge, pointing outwards
            y, marker = (
                (lo + 0.015 * (hi - lo), "v") if f < lo else (hi - 0.015 * (hi - lo), "^") if f > hi else (f, "o")
            )
            points[method].append((index, y, marker))
        handles.append(
            Line2D([], [], marker="o", ls="none", color=color, ms=BASE_SIZE, label=f"{name}: SNR {snr_db:g} dB")
        )
    for method, method_points in points.items():
        for cluster in _overlapping(method_points, OVERLAP * (hi - lo)):
            # The first condition (the lowest noise) is the smallest and on top, the next ones are larger behind it
            for rank, (index, y, marker) in enumerate(sorted(cluster)):
                ax.plot(
                    [col_x[method]],
                    [y],
                    marker,
                    color=conditions[index][2],
                    ms=BASE_SIZE + SIZE_STEP * rank,
                    mec=SURFACE,
                    mew=0.8,
                    zorder=10 - rank,
                )
    ax.set_xlim(-0.5, x_end)
    ax.set_ylim(lo, hi)
    ax.set_xticks(list(col_x.values()))
    ax.set_xticklabels(
        [_row_label(name, method_params) for name in col_x], rotation=45, ha="right", rotation_mode="anchor"
    )
    ax.yaxis.set_major_locator(MultipleLocator(halfwidth / 5))
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.set_ylabel(f"estimated frequency, Hz (grid step {grid.df:g} Hz)", color=INK_2, fontsize=8)
    ax.set_xlabel(
        f"a point is the median of {runs} runs; a triangle on the edge: the estimate is beyond the axis",
        color=INK_2,
        fontsize=8,
    )
    ax.grid(axis="y", color=FINE_GRID, lw=0.6)
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE)
    print(f"{out_path}: {len(METHODS)} methods, {len(conditions)} noise conditions")


def main(out_dir: Path) -> None:
    """Write caf_peak.png and method_estimates.png for the README example to `out_dir`."""
    example = generate(SignalSpec(shift=SHIFT_HZ, snr_db=SNR_DB), EXAMPLE_SEED)  # the pair of the README example
    plot_caf_peak(example.ref, example.rx, EXAMPLE_GRID, out_dir / "caf_peak.png", shift=SHIFT_HZ)
    clean = generate(SignalSpec(shift=SHIFT_HZ), EXAMPLE_SEED)  # no noise: plot_estimates adds it
    plot_estimates(clean.ref, clean.rx, EXAMPLE_GRID, out_dir / "method_estimates.png", shift=SHIFT_HZ)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/img"))

"""Figure for the README: the peak of the CAF, a coarse frequency grid and the refined estimate.

python tools/docs/plot_readme_figure.py docs/img/estimate_example.png   (needs matplotlib, not a dependency)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

SHIFT_HZ = 2345.6
FS = 600e3
GRID_STEP_HZ = 1.0
# Categorical slots 1-3 of the reference palette (light surface), text and surface tokens
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
X_WINDOW = (2338.0, 2354.0)  # Hz around the peak
Y_LO, Y_HI = 0.96, 1.012  # the y axis shows only the top of the peak
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def main(out_path: Path) -> None:
    pair = generate(SignalSpec(shift=SHIFT_HZ, snr_db=10.0), seed=1)
    full_band = GridSpec(fs=FS, f_min=0.0, f_max=10e3, df=GRID_STEP_HZ)
    coarse_hat = cafest.estimate("czt", pair.ref, pair.rx, full_band).f_hat
    refined_hat = cafest.estimate("hierarchical", pair.ref, pair.rx, full_band).f_hat

    lo, hi = 2325.0, 2367.0
    fine = cafest.estimate("czt", pair.ref, pair.rx, GridSpec(FS, lo, hi, 0.1), keep_caf=True)
    nodes = cafest.estimate("czt", pair.ref, pair.rx, GridSpec(FS, lo, hi, GRID_STEP_HZ), keep_caf=True)
    scale = np.abs(fine.caf).max()
    f_fine = np.arange(lo, hi + 0.05, 0.1)
    f_nodes = np.arange(lo, hi + 0.05, GRID_STEP_HZ)

    top_of_peak = 1.0
    true_top = top_of_peak + 0.6 * (Y_HI - top_of_peak)  # the true-shift line ends above the peak
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(f_fine, np.abs(fine.caf) / scale, color=BLUE, lw=1.8, solid_capstyle="round", label="CAF (0.1 Hz step)")
    ax.plot(
        f_nodes,
        np.abs(nodes.caf) / scale,
        "o",
        color=ORANGE,
        ms=6.5,
        mec=SURFACE,
        mew=1.4,
        label=f"{GRID_STEP_HZ:g} Hz grid nodes",
    )
    tick_top = Y_LO + 0.12 * (Y_HI - Y_LO)
    ax.vlines(refined_hat, Y_LO, tick_top, color=AQUA, lw=3.0, label="refined estimate (hierarchical)")

    ax.vlines(SHIFT_HZ, Y_LO, true_top, color=INK_2, lw=1.0)
    ax.annotate(
        f"true shift {SHIFT_HZ:g} Hz",
        (SHIFT_HZ, true_top),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        color=INK,
    )
    top = np.abs(nodes.caf).argmax()
    ax.annotate(
        f"czt: {coarse_hat:g} Hz",
        (f_nodes[top], np.abs(nodes.caf)[top] / scale),
        xytext=(14, 8),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8, "shrinkA": 0, "shrinkB": 4},
    )

    ax.set_xlim(*X_WINDOW)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_yticks(np.arange(Y_LO, 1.0001, 0.01))
    ax.set_xlabel("frequency, Hz", color=INK_2, fontsize=8)
    ax.set_ylabel("|CAF| relative to its peak", color=INK_2, fontsize=8)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE)
    print(f"{out_path}: czt {coarse_hat}, hierarchical {refined_hat}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/img/estimate_example.png"))

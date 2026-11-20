"""Plot docs/logs/block_decim_study.csv (needs matplotlib; run in any environment that has it, not a package
dependency)."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]  # validated reference palette, fixed order

rows = list(csv.DictReader(open("docs/logs/block_decim_study.csv")))
shifts = sorted({float(r["shift_hz"]) for r in rows})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
for ax, key, title, ylab in (
    (axes[0], "rmse_over_crb", "Estimation error vs CRB", "RMSE / CRB (known clean reference)"),
    (axes[1], "amp_ratio_vs_d1", "Peak amplitude loss from block summation", "|A_d| / |A_1|"),
):
    ax.set_facecolor(SURFACE)
    for i, s in enumerate(shifts):
        pts = [(int(r["d"]), float(r[key])) for r in rows if float(r["shift_hz"]) == s and r[key] not in ("", "None")]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=SERIES[i],
            lw=2,
            marker="o",
            ms=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=f"shift {s:g} Hz",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("decimation d (missing points: band beyond fs/(2d), aliased)", color=MUTED)
    ax.set_ylabel(ylab, color=MUTED)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, color="#e6e5e0", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED)
axes[0].axhline(1.0, color=MUTED, lw=1, ls="--")
axes[1].legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left")
fig.suptitle(
    "block-decim block decimation: N = 10000, fs = 600 kHz, SNR 10 dB, known delay, R = 300 (fixed seeds)",
    color=INK,
    fontsize=11,
    x=0.01,
    ha="left",
)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("docs/logs/block_decim_study.png", dpi=140, facecolor=SURFACE)
print("saved")

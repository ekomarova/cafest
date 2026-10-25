"""Dev-set scan of the matrix order fraction p/N for capon-burg (Burg), capon-sample and music (the selection rule was
fixed before this run).

Paired data: every configuration sees the same realisations. Dev seed 777 (never used by the evaluation runs).
score(p/N) = mean over SNR of RMSE / CRB(a). Writes docs/logs/order_scan_dev.{json,txt}.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import cafest
from cafest import GridSpec
from cafest.core import crlb
from cafest.core.signals import SignalSpec, generate

FS, N = 600e3, 10000
DEV_SEED = 777
FRACTIONS = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05)  # 0.05 added after pass 1 (optimum at the edge); cap: cost ~ p^2 F
CODE_VARIANT = {"capon-burg": 1 / 90, "capon-sample": 1 / 90, "music": 1 / 110}
SNRS = (0.0, 10.0, 20.0)
GRID = GridSpec(FS, 0.0, 10000.0, 1.0)


def main(reps=60):
    t0 = time.time()
    res = {m: {} for m in CODE_VARIANT}
    for snr in SNRS:
        sigma = crlb.tone_std_hz(FS, N, snr)
        ss = np.random.SeedSequence([DEV_SEED, int(snr)])
        rng = np.random.default_rng(ss.spawn(1)[0])
        errs = {m: {} for m in CODE_VARIANT}
        for sub in ss.spawn(reps + 1)[1:]:
            shift = float(rng.uniform(100.0, 9900.0))
            p = generate(SignalSpec(n=N, snr_db=snr, shift=shift, delay=float(rng.uniform(0, 3))), sub)
            for m, cv in CODE_VARIANT.items():
                for fr in FRACTIONS + (cv,):
                    e = cafest.estimate(m, p.ref, p.rx, GRID, order_frac=fr).f_hat - shift
                    errs[m].setdefault(fr, []).append(e)
        for m in CODE_VARIANT:
            for fr, e in errs[m].items():
                rmse = float(np.sqrt(np.mean(np.square(e))))
                res[m].setdefault(str(fr), {})[str(snr)] = {
                    "rmse": rmse,
                    "ratio": rmse / sigma,
                    "bias": float(np.mean(e)),
                }
        print(f"SNR {snr} done {time.time() - t0:.0f}s", flush=True)
    out = {}
    lines = []
    for m in CODE_VARIANT:
        rows = []
        for fr, d in res[m].items():
            score = float(np.mean([d[str(s)]["ratio"] for s in SNRS]))
            rows.append((float(fr), score))
            lines.append(
                f"{m:10s} p/N={float(fr):.5f} (p={max(2, round(float(fr) * N)):4d}) score {score:7.3f}  "
                + "  ".join(f"{s:g}dB: {d[str(s)]['rmse']:.4f} Hz ({d[str(s)]['ratio']:.2f}xCRB)" for s in SNRS)
            )
        best = min(sc for _, sc in rows)
        eligible = sorted(fr for fr, sc in rows if sc <= 1.10 * best and fr in FRACTIONS)
        out[m] = {"best_score": best, "chosen_fraction": eligible[0] if eligible else None}
        lines.append(
            f"==> {m}: best score {best:.3f}; smallest fraction within 1.10x of best (scan fractions only): "
            f"{out[m]['chosen_fraction']}"
        )
    json.dump(
        {"results": res, "choice": out, "reps": reps, "N": N, "snrs": SNRS},
        open("docs/logs/order_scan_dev.json", "w"),
        indent=1,
    )
    open("docs/logs/order_scan_dev.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)

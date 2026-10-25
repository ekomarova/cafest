"""block-decim: bias and RMSE of the frequency estimate as functions of the decimation d and the shift (dev seeds).

Mode A (delay known), clean reference, SNR 10 dB, N = 10000, fs = 600 kHz, local band +-20 Hz around the shift, step 1
Hz,
estimate = block-decim grid peak + 3-point parabolic refinement. CRB: scenario (a). Writes
docs/logs/block_decim_study.csv.
"""

from __future__ import annotations

import csv
import sys

import numpy as np

import cafest
from cafest import GridSpec
from cafest.core import crlb
from cafest.core.signals import SignalSpec, generate
from cafest.methods.parabolic_interp import parabolic_offset

FS, N, SNR = 600e3, 10000, 10.0
DS = (1, 2, 4, 8, 16, 32, 64)
SHIFTS = (50.0, 500.0, 2000.0, 5000.0, 8000.0, 10000.0)


def one(d, shift_c, seed):
    rng = np.random.default_rng(seed)
    shift = shift_c + float(rng.uniform(-0.5, 0.5))
    p = generate(SignalSpec(n=N, snr_db=SNR, shift=shift), seed)
    f_lo = float(np.floor(shift_c) - 20)
    g = GridSpec(FS, f_lo, f_lo + 40.0, 1.0)
    caf = np.abs(cafest.estimate("block-decim", p.ref, p.rx, g, d=d, keep_caf=True).caf)
    j = int(np.argmax(caf))
    off = 0.0 if j in (0, len(caf) - 1) else parabolic_offset(caf[j - 1], caf[j], caf[j + 1])
    return (g.f_min + j + off) - shift, caf[j]


def main(reps=300):
    sigma = crlb.tone_std_hz(FS, N, SNR)
    rows = []
    for shift_c in SHIFTS:
        base = None
        for d in DS:
            if shift_c + 21 > FS / (2 * d):
                rows.append((d, shift_c, None, None, None, None, "aliased"))
                continue
            ss = np.random.SeedSequence([777, int(shift_c), d])
            res = [one(d, shift_c, s) for s in ss.spawn(reps)]
            err = np.array([e for e, _ in res])
            amp = float(np.mean([a for _, a in res]))
            base = amp if d == 1 else base
            rmse = float(np.sqrt(np.mean(err**2)))
            rows.append((d, shift_c, float(err.mean()), rmse, rmse / sigma, amp / (base or amp), ""))
            print(
                f"shift {shift_c:8.1f} d={d:3d}: bias {err.mean():+8.4f} Hz  rmse {rmse:8.4f} Hz  "
                f"rmse/CRB {rmse / sigma:6.3f}  |A|/|A(d=1)| {amp / (base or amp):6.3f}",
                flush=True,
            )
    with open("docs/logs/block_decim_study.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d", "shift_hz", "bias_hz", "rmse_hz", "rmse_over_crb", "amp_ratio_vs_d1", "note"])
        w.writerows(rows)
    print("CRB sigma", sigma)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)

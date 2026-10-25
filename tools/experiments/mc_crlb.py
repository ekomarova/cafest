"""Monte-Carlo: efficiency of the ML-like estimator (czt band 0.01 Hz + parabolic refinement, i.e. parabolic-interp base
czt)."""

from __future__ import annotations

import sys
import time

import numpy as np

import cafest
from cafest import GridSpec
from cafest.core import crlb
from cafest.core.signals import SignalSpec, generate

FS = 600e3


def run(n, snr_db, noisy, reps, seed=20210501):
    ss = np.random.SeedSequence([seed, n, int(snr_db * 10), 0 if noisy == "rx" else 1])
    rng = np.random.default_rng(ss.spawn(1)[0])
    g = GridSpec(FS, 4990.0, 5010.0, 0.01)
    err = np.empty(reps)
    for r, sub in enumerate(ss.spawn(reps + 1)[1:]):
        shift = 5000.0 + float(rng.uniform(0.0, 1.0))
        p = generate(SignalSpec(n=n, snr_db=snr_db, noisy=noisy, shift=shift, delay=float(rng.uniform(0, 3))), sub)
        err[r] = cafest.estimate("parabolic-interp", p.ref, p.rx, g, base="czt").f_hat - shift
    return err


def report(n, snr_db, noisy, reps):
    err = run(n, snr_db, noisy, reps)
    v = float(np.mean(err**2))
    if noisy == "rx":
        b = {"CRB (a)": crlb.tone_std_hz(FS, n, snr_db)}
    else:
        b = {
            "CRB det (b)": crlb.det_std_hz(FS, n, snr_db, snr_db),
            "cross-term form": crlb.cross_term_form_std_hz(FS, n, snr_db, snr_db),
        }
    se = np.sqrt(2.0 / (reps - 1))
    s = (
        f"N={n} SNR={snr_db:5.1f} dB {noisy:4s} R={reps}: rmse {np.sqrt(v):.4f} Hz (bias {err.mean():+.4f}); "
        + "; ".join(f"var/{k} = {v / x**2:.3f}" for k, x in b.items())
        + f"  (+-{se:.3f} rel. sampling error of the variance)"
    )
    print(s, flush=True)
    return s


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    t = time.time()
    for snr in (20.0, 25.0, 30.0):
        report(2000, snr, "rx", reps)
    for snr in (0.0, 5.0, 20.0, 30.0):
        report(2000, snr, "both", reps)
    print("elapsed", round(time.time() - t, 1), "s")

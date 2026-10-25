"""Scan the overlap-save section length L = c*M (and the GPU-code variant nfft = 8*step2(M)) on the DEV set.

Speed only: all variants give the same CAF (tests/test_filterbank.py). Writes docs/logs/l_scan_dev.json.
"""

from __future__ import annotations

import json
import time

import numpy as np

from cafest.core.signals import SignalSpec, generate
from cafest.methods import filterbank_overlap_save as fb_overlap_save

FS, DEV_SEED = 600e3, 777


def step2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def main(n=10000, nf=201, widths=(1, 101, 1001), reps=3):
    p = generate(SignalSpec(n=n, snr_db=10.0, noisy="both", shift=5000.3, delay=1.1), seed=DEV_SEED)
    freqs = 4900.0 + np.arange(nf)
    variants = [(f"c={c}", dict(c=c)) for c in (1, 2, 4, 8)] + [("gpu 8*step2(M)", dict(nfft=8 * step2(n)))]
    out = {}
    for w in widths:
        lags = (-(w // 2), w // 2)
        for name, kw in variants:
            best = None
            for _ in range(reps):
                t0 = time.perf_counter()
                res, plan = fb_overlap_save.caf_filterbank_os(p.ref, p.rx, freqs, FS, lags, **kw)
                dt = time.perf_counter() - t0
                best = dt if best is None or dt < best else best
            out[f"W={w} {name}"] = {
                "seconds": best,
                "nfft": plan["nfft"],
                "blocks": plan["n_blocks"],
                "filters_per_chunk": plan["filters_per_chunk"],
            }
            print(f"W={w:5d} {name:16s} nfft={plan['nfft']:7d} blocks={plan['n_blocks']:2d} {best * 1e3:9.1f} ms")
    json.dump(out, open("docs/logs/l_scan_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()

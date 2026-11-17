"""Time per call of the expensive refinement methods at the frozen orders (to estimate the time budget of a full
evaluation). Run in a fresh process per thread setting: python tools/benchmarks/time_estimate.py [workers]"""

from __future__ import annotations

import json
import os
import sys
import time

import scipy.fft

import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

FS = 600e3
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
g = GridSpec(FS, 0.0, 10000.0, 1.0)
rows = []
with scipy.fft.set_workers(workers):  # FFT threads for every method
    for n in (1000, 2000, 5000, 10000):
        p = generate(SignalSpec(n=n, snr_db=10.0, shift=5004.37, delay=0.3), seed=3)
        for m in ("capon-burg", "capon-sample", "music", "hierarchical", "fft-unpadded", "fft-zeropad", "czt"):
            cafest.estimate(m, p.ref, p.rx, g)  # warm-up
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                r = cafest.estimate(m, p.ref, p.rx, g)
                ts.append(time.perf_counter() - t0)
            d = r.diagnostics
            rows.append({"N": n, "method": m, "order": d.get("order"), "n_fine": d.get("n_fine"), "seconds": min(ts)})
            print(
                f"workers={workers} VECLIB={os.environ.get('VECLIB_MAXIMUM_THREADS')} N={n:6d} {m:10s} "
                f"order={d.get('order')} n_fine={d.get('n_fine')} best-of-3 {min(ts) * 1e3:9.1f} ms",
                flush=True,
            )
json.dump(rows, open(f"docs/logs/part2_time_estimate_w{workers}.json", "w"), indent=1)

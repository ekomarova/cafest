"""Stage profile of the NumPy implementations on the DEVELOPMENT data set (seed 777, not the evaluation seeds)."""

from __future__ import annotations

import json
import time

import numpy as np

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

FS = 600e3
DEV_SEED = 777


def run(method, p, g, reps=3, **kw):
    best = None
    for _ in range(reps):
        r = cafest.estimate(method, p.ref, p.rx, g, **kw)
        st = r.diagnostics["stage_time"]
        tot = sum(st.values())
        if best is None or tot < best[0]:
            best = (tot, st)
    return best


def main(n=10000, band=(4900.0, 5100.0)):
    p = generate(SignalSpec(n=n, snr_db=10.0, noisy="both", shift=5000.3, delay=1.1), seed=DEV_SEED)
    out = {}
    g_band = GridSpec(FS, band[0], band[1], 1.0)
    g_full = GridSpec(FS, 0.0, 10000.0, 1.0)
    cases = [
        ("fft-unpadded K=1", "fft-unpadded", g_full, {"k": 1}),
        ("fft-unpadded K=32", "fft-unpadded", g_full, {"k": 32}),
        ("fft-zeropad full 0-10k df=1", "fft-zeropad", g_full, {}),
        ("czt full 0-10k df=1", "czt", g_full, {}),
        (f"filterbank-overlap-save c=2 band {int(band[1] - band[0])}", "filterbank-overlap-save", g_band, {"c": 2}),
        (f"filterbank-overlap-save c=8 band {int(band[1] - band[0])}", "filterbank-overlap-save", g_band, {"c": 8}),
        (f"filterbank-scipy band {int(band[1] - band[0])}", "filterbank-scipy", g_band, {}),
    ]
    for name, m, g, kw in cases:
        tot, st = run(m, p, g, **kw)
        out[name] = {"total_s": tot, **{k: round(v, 6) for k, v in st.items()}}
        print(f"{name:34s} total {tot * 1e3:9.2f} ms  " + "  ".join(f"{k} {v * 1e3:8.2f}" for k, v in st.items()))
    # micro-profile of the elementwise pieces at full scale
    from cafest.methods import filter_bank

    ref = p.ref
    f = g_band.freqs()
    t0 = time.perf_counter()
    filter_bank.bank(ref, f, FS)
    t_bank = time.perf_counter() - t0
    print(f"bank build {len(f)} filters x {n}: {t_bank * 1e3:.1f} ms -> {t_bank / len(f) / n * 1e9:.1f} ns per element")
    out["bank_ns_per_element"] = t_bank / len(f) / n * 1e9
    a = np.random.default_rng(0).standard_normal(10**7) + 1j * np.random.default_rng(1).standard_normal(10**7)
    t0 = time.perf_counter()
    np.argmax(np.abs(a))
    t_abs = time.perf_counter() - t0
    print(f"abs+argmax 1e7 complex: {t_abs * 1e3:.1f} ms")
    out["abs_argmax_1e7_ms"] = t_abs * 1e3
    json.dump(out, open("docs/logs/profile_numpy.json", "w"), indent=1)


if __name__ == "__main__":
    main()

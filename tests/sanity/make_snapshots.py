"""Write tests/sanity/snapshots/estimates.json: estimates of every method on three fixed scenarios.

Run only after the sanity results have been checked:  uv run python tests/sanity/make_snapshots.py
"""

from __future__ import annotations

import json
from pathlib import Path

from sanity_common import ALL, FS, GridSpec, pair, run, seed, snr_for

OUT = Path(__file__).parent / "snapshots" / "estimates.json"


def scenarios():
    g_a = GridSpec(FS, -10e3, 10e3, 10.0)
    g_b = GridSpec(FS, 0.0, 10e3, 100.0)
    yield "mode-A-noisy-10dB", g_a, {}, lambda m: pair("msk", 3000, shift=2345.6, snr_db=10.0, sd=seed(16, 1))
    yield "mode-A-noiseless", g_a, {}, lambda m: pair("msk", 3000, shift=2345.6, snr_db=snr_for(m), sd=seed(16, 2))
    yield (
        "mode-B-psk2-delay-37-20dB",
        g_b,
        {"mode": "B", "lags": (0, 200)},
        lambda m: pair("psk2", 2000, delay=37, shift=1234.5, snr_db=20.0, sd=seed(16, 3), ext=100),
    )


def compute():
    out = {}
    for name, grid, kw, make in scenarios():
        out[name] = {}
        for m in ALL:
            s1, s2 = make(m)
            r = run(m, s1, s2, grid, **kw)
            out[name][m.id] = [r.f_hat, r.tau_hat]
    return out


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(compute(), indent=1))
    print("wrote", OUT)

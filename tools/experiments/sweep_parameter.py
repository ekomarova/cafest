"""Sweep one parameter of one method over a list of values on signals you pass in: error, time, suggested value.

Use it to choose a default such as `order_frac` of capon-burg / capon-sample / music, `c` of filterbank-overlap-save,
`step_hz` of the fine grid, `d` of block-decim or `k` of fft-unpadded. The signals are not generated here: make them
with `cafest.signals` or take them from anywhere. Signals are given in groups (for example one group per SNR, or per
lag window); every group counts equally in the score.

Error needs the true shift of every pair (criterion "rmse"); without shifts only the time can be compared (criterion
"time"), which is enough for parameters that do not change the result, like `c`.

    import sys; sys.path.insert(0, "tools/experiments")
    from sweep_parameter import Group, sweep
    from cafest import GridSpec
    from cafest.signals import SignalSpec, generate

    cases = {}
    for snr in (0.0, 10.0, 20.0):
        pairs = [generate(SignalSpec(n=10000, snr_db=snr, shift=s, delay=1.1), seed=i) for i, s in enumerate(shifts)]
        cases[f"{snr:g} dB"] = Group([(p.ref, p.rx, s) for p, s in zip(pairs, shifts)])
    grid = GridSpec(fs=600e3, f_min=0.0, f_max=10000.0, df=1.0)
    sweep("music", "order_frac", [0.005, 0.01, 0.02, 0.05], cases, grid)

    # time only, one group per lag window: no shifts needed; a narrow band keeps the filter bank fast
    windows = {f"{w} lags": Group([(ref, rx, None)], {"lags": (-(w // 2), w // 2)}) for w in (1, 101, 1001)}
    narrow = GridSpec(fs=600e3, f_min=4900.0, f_max=5100.0, df=1.0)
    sweep("filterbank-overlap-save", "c", [1, 2, 4, 8], windows, narrow, criterion="time", reps=3)
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

import cafest
from cafest import GridSpec

Case = tuple[
    ArrayLike, ArrayLike, float | None
]  # ref, rx, true shift in Hz (None: unknown); lag 0 unless `lags` is set


@dataclass(frozen=True)
class Group:
    """Signal pairs measured together, and extra keyword arguments of `cafest.estimate` for them (e.g. `lags`)."""

    pairs: Sequence[Case]
    params: Mapping[str, Any] = field(default_factory=dict)


def _prepare(
    cases: Mapping[str, Group], param: str, criterion: str
) -> dict[str, list[tuple[np.ndarray, np.ndarray, float | None]]]:
    """The pairs as complex128 arrays; raises ValueError (with the values) for a bad group or signal pair."""
    if not cases:
        raise ValueError("cases must contain at least one group")
    out: dict[str, list[tuple[np.ndarray, np.ndarray, float | None]]] = {}
    for name, group in cases.items():
        if not group.pairs:
            raise ValueError(f"group {name!r} has no signal pairs")
        if param in group.params:
            raise ValueError(f"group {name!r} fixes the swept parameter {param!r} in params {dict(group.params)}")
        out[name] = []
        for i, (ref, rx, shift) in enumerate(group.pairs):
            ref_a, rx_a = (np.ascontiguousarray(x, dtype=np.complex128) for x in (ref, rx))
            if ref_a.ndim != 1 or ref_a.shape != rx_a.shape:
                raise ValueError(
                    f"group {name!r}, pair {i}: ref and rx must be 1-D of equal length, got shapes "
                    f"{ref_a.shape} and {rx_a.shape}"
                )
            if not (np.isfinite(ref_a).all() and np.isfinite(rx_a).all()):
                raise ValueError(f"group {name!r}, pair {i}: ref or rx contains NaN or infinity")
            if shift is None and criterion == "rmse":
                raise ValueError(f"group {name!r}, pair {i}: criterion 'rmse' needs the true shift, got None")
            if shift is not None and not np.isfinite(shift):
                raise ValueError(f"group {name!r}, pair {i}: the shift must be finite, got {shift}")
            out[name].append((ref_a, rx_a, None if shift is None else float(shift)))
    return out


def _ratio(value: float, best: float) -> float:
    """value / best, with 1.0 when value <= best (also both zero) and infinity when only `best` is zero."""
    if value <= best:
        return 1.0
    return value / best if best > 0 else float("inf")


def _scalar(v: Any) -> Any:
    """A JSON-safe Python scalar, or None for anything that is not a plain number or string."""
    if isinstance(v, np.generic):
        v = v.item()
    return v if isinstance(v, bool | int | float | str) else None


def _edge(values: Sequence[Any], best: Any) -> str | None:
    """ "upper" or "lower" when the best value is the largest or smallest of numeric `values`, else None."""
    if len(values) < 2 or any(isinstance(v, bool) or not isinstance(v, int | float) for v in values):
        return None
    if best == max(values):
        return "upper"
    return "lower" if best == min(values) else None


def sweep(
    method: str,
    param: str,
    values: Sequence[Any],
    cases: Mapping[str, Group],
    grid: GridSpec,
    *,
    criterion: str = "rmse",
    tolerance: float = 1.10,
    reps: int = 1,
    out_path: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Run `method` with `param` = each of `values` on every group of `cases`; return errors, times and a suggestion.

    `criterion`: "rmse" scores a value by the RMSE (Hz) of the frequency estimate, "time" by the seconds per call. The
    score of a value is the mean over groups of its metric divided by the smallest metric of that group over all
    values, so 1.0 means best in every group. For "rmse" the suggested value is the fastest one whose score is within
    `tolerance` times the best score (a cheap value that is almost as good); for "time" it is the fastest one.
    `at_edge` is "upper" or "lower" when the best numeric value is the largest or smallest one tried: the metric may
    keep improving beyond it, so try more values. `reps`: timed calls per pair, the fastest is kept, after one untimed
    warm-up call when reps > 1 (with reps = 1 the first FFT plans and caches are included in the time). Returns a dict
    with `rows`, `scores` and `choice`; also written to `out_path` as JSON when given. Raises ValueError with the
    offending values for a bad argument.
    """
    registry = cafest.list_methods()
    if method not in registry:
        raise ValueError(f"unknown method {method!r}, registered: {sorted(registry)}")
    accepted = set(inspect.signature(registry[method].fn).parameters)
    if param not in accepted:
        raise ValueError(f"method {method!r} has no parameter {param!r}, parameters: {sorted(accepted)}")
    if criterion not in ("rmse", "time"):
        raise ValueError(f"criterion must be 'rmse' or 'time', got {criterion!r}")
    if not len(values):
        raise ValueError("values must contain at least one value")
    if tolerance < 1.0:
        raise ValueError(f"tolerance must be at least 1, got {tolerance}")
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    prepared = _prepare(cases, param, criterion)

    rows: list[dict] = []
    for i, value in enumerate(values):
        for name, items in prepared.items():
            errs: list[float] = []
            secs: list[float] = []
            info: dict = {}
            for j, (ref, rx, shift) in enumerate(items):
                kw = {**cases[name].params, param: value}
                if reps > 1:
                    cafest.estimate(method, ref, rx, grid, **kw)  # warm-up
                best = float("inf")
                for rep in range(reps):
                    t0 = time.perf_counter()
                    r = cafest.estimate(method, ref, rx, grid, **kw)
                    best = min(best, time.perf_counter() - t0)
                    if rep == 0 and shift is not None:
                        errs.append(r.f_hat - shift)
                    if rep == 0 and j == 0:
                        info = {k: s for k, v in r.diagnostics.items() if (s := _scalar(v)) is not None}
                secs.append(best)
            e = np.asarray(errs)
            rows.append(
                {
                    "index": i,
                    "value": value,
                    "group": name,
                    "n_pairs": len(items),
                    "rmse_hz": float(np.sqrt(np.mean(e**2))) if len(e) == len(items) else None,
                    "bias_hz": float(np.mean(e)) if len(e) == len(items) else None,
                    "seconds": float(np.mean(secs)),
                    "info": info,  # scalar diagnostics of the first pair of the group
                }
            )

    key = "rmse_hz" if criterion == "rmse" else "seconds"
    cell = {(r["index"], r["group"]): r for r in rows}
    best_in_group = {g: min(cell[i, g][key] for i in range(len(values))) for g in prepared}
    score = [float(np.mean([_ratio(cell[i, g][key], best_in_group[g]) for g in prepared])) for i in range(len(values))]
    mean_time = [float(np.mean([cell[i, g]["seconds"] for g in prepared])) for i in range(len(values))]
    best_i = int(np.argmin(score))
    if criterion == "rmse":
        eligible = [i for i in range(len(values)) if score[i] <= tolerance * score[best_i]]
        pick = min(eligible, key=lambda i: mean_time[i])
    else:
        pick = min(range(len(values)), key=lambda i: mean_time[i])
    choice = {
        "value": values[pick],
        "best_value": values[best_i],
        "best_score": score[best_i],
        "at_edge": _edge(list(values), values[best_i]),
    }

    if verbose:
        print(f"{method}: {param}, criterion {criterion}, groups {list(prepared)}")
        for i, value in enumerate(values):
            per_group = "  ".join(
                f"{g}: "
                + (f"{cell[i, g]['rmse_hz']:.4g} Hz, " if cell[i, g]["rmse_hz"] is not None else "")
                + f"{cell[i, g]['seconds'] * 1e3:.1f} ms"
                for g in prepared
            )
            print(f"  {param}={value!s:10s} score {score[i]:7.3f}  {per_group}")
        note = (
            f"; the best value is the {choice['at_edge']} edge of the values tried, try more"
            if choice["at_edge"]
            else ""
        )
        print(f"==> suggested {param} = {choice['value']} (best by {criterion}: {choice['best_value']}){note}")

    result = {
        "method": method,
        "param": param,
        "criterion": criterion,
        "tolerance": tolerance,
        "grid": asdict(grid),
        "rows": rows,
        "scores": score,
        "choice": choice,
    }
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + "\n")
    return result

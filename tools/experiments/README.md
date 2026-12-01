# Experiments

## sweep_parameter.py

Runs one parameter of one method over a list of values on signals you pass in, and reports the error, the time and a
suggested value. Use it to choose a default for your own data: `order_frac` of `capon-burg`, `capon-sample` and
`music`, `c` of `filterbank-overlap-save`, `step_hz` or `halfwidth_hz` of the fine grid, `d` of `block-decim`, `k` of
`fft-unpadded`, `q` of `music`, `tol_hz` of `dtft-newton`, or any other keyword argument of a method.

The signals are not generated here: make them with `cafest.signals` or take them from anywhere. The defaults of the
package were chosen on one synthetic development set (N = 10000, fs = 600 kHz); other N, SNR or band can have another
best value.

### Run

From the repository root (the package must be installed: `uv sync && uv pip install .`), in Python or a notebook.
The error of the frequency estimate needs the true shift of every pair:

```python
import sys; sys.path.insert(0, "tools/experiments")
from sweep_parameter import Group, sweep
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

shifts = [1500.3, 4200.7, 7800.1, 9100.9]
cases = {}
for snr in (0.0, 10.0, 20.0):
    pairs = [generate(SignalSpec(n=10000, snr_db=snr, shift=s, delay=1.1), seed=i) for i, s in enumerate(shifts)]
    cases[f"{snr:g} dB"] = Group([(p.ref, p.rx, s) for p, s in zip(pairs, shifts)])

grid = GridSpec(fs=600e3, f_min=0.0, f_max=10000.0, df=1.0)
sweep("music", "order_frac", [0.005, 0.01, 0.02, 0.05], cases, grid)
```

A parameter that does not change the result, like `c`, can be compared by time alone, without shifts. Here every group
is a lag window. A narrow band keeps the run short (the filter bank costs time for every frequency of the grid):

```python
ref, rx = pairs[0].ref, pairs[0].rx   # any pair of signals
windows = {f"{w} lags": Group([(ref, rx, None)], {"lags": (-(w // 2), w // 2)}) for w in (1, 101, 1001)}
narrow = GridSpec(fs=600e3, f_min=4900.0, f_max=5100.0, df=1.0)
sweep("filterbank-overlap-save", "c", [1, 2, 4, 8], windows, narrow, criterion="time", reps=3)
```

### Parameters

`sweep(method, param, values, cases, grid, *, criterion="rmse", tolerance=1.10, reps=1, out_path=None, verbose=True)`

| parameter | meaning |
|---|---|
| `method`, `param` | registry name of the method and the name of its keyword argument to sweep; an unknown name raises `ValueError` listing the valid ones |
| `values` | the values to try, in any order; numbers or other values such as `"svd"` and `"eigh"` |
| `cases` | `{group name: Group(pairs, params)}`. `pairs` is a list of `(ref, rx, shift)`: 1-D signals of equal length and the true shift in Hz (`None` if unknown). `params` is a dict of extra keyword arguments of `estimate()` for this group, such as `lags`; it must not contain `param`. The lag is not searched unless `lags` is given |
| `grid` | `GridSpec(fs, f_min, f_max, df)` that every call searches; `fs` must be the real sampling rate of the signals |
| `criterion` | `"rmse"`: score by the RMSE of the frequency estimate, needs a true shift for every pair. `"time"`: score by the seconds per call, no shifts needed. Default `"rmse"` |
| `tolerance` | with `"rmse"`: how much worse than the best score a value may be and still be suggested if it is faster. At least 1. Default 1.10 |
| `reps` | timed calls per pair; the fastest is kept, after one untimed warm-up call when `reps > 1`. With 1 the first call includes FFT planning and cold caches, so use 3 or more when the time decides. Default 1 |
| `out_path` | JSON file for the result; its folder is created if missing; `None` writes no file |
| `verbose` | print the table. Default `True` |

Groups are for conditions that must count equally, for example one group per SNR or per lag window.

### How the score and the suggestion work

For every group the metric (RMSE or time) of a value is divided by the smallest metric of that group over all
values. The score of a value is the mean of these ratios over the groups, so 1.0 means best in every group.

- `criterion="rmse"`: the suggested value is the fastest one whose score is within `tolerance` times the best score.
  This picks a cheap setting that is almost as good as the best one.
- `criterion="time"`: the suggested value is the fastest one.

The ratio is relative to the best value, not to the Cramér–Rao bound, so scores of different runs are comparable only
when the signals and the values are the same.

### Printed table

```
music: order_frac, criterion rmse, groups ['0 dB', '20 dB']
  order_frac=0.005      score   8.815  0 dB: 111.7 Hz, 11.3 ms  20 dB: 1.74 Hz, 8.6 ms
  order_frac=0.01       score   4.189  0 dB: 47.64 Hz, 22.4 ms  20 dB: 1.433 Hz, 20.9 ms
  order_frac=0.02       score   1.779  0 dB: 13.05 Hz, 48.1 ms  20 dB: 1.407 Hz, 39.3 ms
  order_frac=0.05       score   1.000  0 dB: 7.22 Hz, 117.9 ms  20 dB: 0.8043 Hz, 108.6 ms
==> suggested order_frac = 0.05 (best by rmse: 0.05); the best value is the upper edge of the values tried, try more
```

The RMSE is per group, the time is the mean over the pairs of a group. The example is from small test signals
(N = 2000, 5 pairs per group), only to show the format.

When the best value is the largest or the smallest of numeric `values`, the last line says so: the metric may keep
improving beyond it, so try more values. For a parameter that cannot go lower, such as `c = 1`, the warning on the
lower edge can be ignored.

### Output

`sweep` returns a dict and writes the same dict to `out_path` as JSON.

| key | meaning |
|---|---|
| `method`, `param`, `criterion`, `tolerance`, `grid` | what was run |
| `rows` | one entry per value and group: `index` (position in `values`), `value`, `group`, `n_pairs`, `rmse_hz`, `bias_hz` (both `None` without shifts), `seconds`, `info` |
| `scores` | the score of each value, in the order of `values` |
| `choice` | `value` (suggested), `best_value`, `best_score`, `at_edge` (`"upper"`, `"lower"` or `None`) |

`info` is the scalar diagnostics of the first pair of the group (for example `order` and `n_fine` for `music`, `nfft` and
`n_blocks` for `filterbank-overlap-save`).

Invalid input raises `ValueError` with the offending values: an unknown method or parameter, no values, an empty
group, signals that are not 1-D or have unequal length, NaN or infinity, a missing shift with `criterion="rmse"`,
`tolerance` below 1, `reps` below 1.

### Notes

- Time depends on the machine and its load; compare runs made on the same machine.
- A method that cannot run on the grid or the signals raises the same error as `estimate()`; the sweep stops.
- `tools/benchmarks/profile_stages.py` times every method by stage; this script compares values of one parameter.

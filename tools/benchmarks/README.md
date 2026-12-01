# Benchmarks

## profile_stages.py

Times every method registered in `cafest` on signals you pass in, in total and per stage (before the FFT, FFT, the
method's main step, peak search). It shows which method is slow and where inside it the time goes. It does not check accuracy.

The methods are taken from `cafest.list_methods()`, so a newly registered method is profiled without editing the
script. The signals are not generated here: make them with `cafest.signals` or take them from anywhere.

### Run

From the repository root (the package must be installed: `uv sync && uv pip install .`), in Python or a notebook:

```python
import sys; sys.path.insert(0, "tools/benchmarks")
from profile_stages import profile
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

p = generate(SignalSpec(n=10000, snr_db=10.0, noisy="both", shift=5000.3), seed=1)
profile(p.ref, p.rx, GridSpec(fs=600e3, f_min=4900.0, f_max=5100.0, df=1.0))
```

Several lengths, to see how the time grows with N (the first N samples of the signals are used; the band must then
contain FFT bins even for the shortest N, see Notes):

```python
profile(p.ref, p.rx, GridSpec(600e3, 0.0, 10000.0, 1.0), ns=(1000, 2000, 5000, 10000), workers=4)
```

### Parameters

`profile(ref, rx, grid, *, ns=None, reps=3, workers=1, out_path=DEFAULT_OUT, verbose=True)`

| parameter | meaning |
|---|---|
| `ref`, `rx` | reference and received signal: 1-D, equal length, at least 2 samples, finite; complex or real, an array or a list. The delay is known, the two are aligned (no lag search is timed). Converted to `complex128` once, the inputs are not changed |
| `grid` | `GridSpec(fs, f_min, f_max, df)`: the frequencies every method searches, Hz, both ends included, and the sampling rate `fs` of `ref` and `rx` (a wrong `fs` gives results in wrong Hz without an error). `(f_max - f_min)/df` must be an integer; `fft-zeropad` also needs `fs/df` to be an integer |
| `ns` | use only the first `n` samples, for every `n` in the tuple. Default `None`: the whole signal |
| `reps` | timed calls per method after one warm-up call; the fastest is reported, which hides noise from caches and other processes. Default 3 |
| `workers` | threads `scipy.fft` may use (the fft stage). It does not change the BLAS threads of the matrix stage of `capon-*` and `music`: set `VECLIB_MAXIMUM_THREADS` (macOS) or `OMP_NUM_THREADS` before starting Python. Use a fresh process for every setting. Default 1 |
| `out_path` | JSON file for the result; its folder is created if missing; `None` writes no file. Default `DEFAULT_OUT`: `tools/benchmarks/logs/profile.json` next to the script, ignored by git |
| `verbose` | print the table while it is measured. Default `True` |

Invalid input raises `ValueError` with the offending values (unequal length, not 1-D, NaN, `ns` outside the signal,
an inconsistent grid).

Every method runs once with its default parameters. Two methods run several times because their cost depends on a
parameter (`VARIANTS` in the script): `fft-unpadded` with `k=1` and `k=32`, `filterbank-overlap-save` with `c=2` and
`c=8`. To time another parameter, add it to `VARIANTS`.

### Printed table

With `verbose=True` a legend is printed once, then the table row by row while it is measured (one table per `n`, times
in milliseconds; `order` and `fine pts` are blank for methods that have none; a method that cannot run prints
`skipped: <reason>`):

```
N = 10000 samples, times in ms
method                             total   prepare       fft      core      peak   order  fine pts
------------------------------------------------------------------------------------------
block-decim                        2.207     0.011     0.765     1.425     0.006
capon-burg                        12.634     0.045     0.069    12.483     0.036      50     12001
music                            421.812     0.974     0.344   420.445     0.049     500     12001
...
```

The column titles are for reading; the JSON keeps the stage names of `cafest`:

| table | JSON |
|---|---|
| `total` | `total_s` (in seconds) |
| `prepare`, `fft`, `core`, `peak` | `pre`, `fft`, `mid`, `post` |
| `order`, `fine pts` | `order`, `n_fine` |

After the tables come the filter-bank build cost and the `abs` + `argmax` time (see `bank_ns_per_element` and
`abs_argmax_1e7_ms` below). `verbose=False` prints nothing; the same numbers are in the returned dict and the JSON.

### Output

The function returns a dict, and writes the same dict to `out_path` as JSON. Times are in seconds.

```json
{
 "signal_length": 10000,
 "grid": {
  "fs": 600000.0,
  "f_min": 4900.0,
  "f_max": 5100.0,
  "df": 1.0
 },
 "workers": 1,
 "blas_threads_env": null,
 "rows": [
  {
   "n": 10000,
   "method": "capon-burg",
   "params": {},
   "total_s": 0.012893624138087034,
   "pre": 5.6e-05,
   "fft": 8.9e-05,
   "mid": 0.012713,
   "post": 3.5e-05,
   "order": 50,
   "n_fine": 12001
  },
  ...
 ],
 "bank_ns_per_element": 21.264676597729252,
 "abs_argmax_1e7_ms": 28.789333999156952
}
```

The example is a real file with only 1 of its 14 rows kept (`...` stands for the others: one per method and parameter
set). Numbers are printed as they are: `total_s` with full precision, the stage times rounded to microseconds, so
`total_s` equals their sum only up to that rounding.

Top level:

| key | meaning |
|---|---|
| `signal_length` | length of `ref` and `rx`, samples |
| `grid` | the grid that was searched |
| `workers` | the `workers` that was used |
| `blas_threads_env` | `VECLIB_MAXIMUM_THREADS` or `OMP_NUM_THREADS` if set, else `null` |
| `bank_ns_per_element` | nanoseconds to build the filter bank per element (frequencies x samples), measured once at the largest `n` |
| `abs_argmax_1e7_ms` | milliseconds for `abs` + `argmax` over 10^7 complex numbers: the cost scale of a peak search |
| `rows` | one entry per method, parameter set and `n`, in registry order |

A row:

| key | meaning |
|---|---|
| `n`, `method` | number of samples used; registry name |
| `params` | extra keyword arguments of `estimate()` for this row, e.g. `{"k": 32}`; `{}` means the defaults |
| `total_s` | seconds of one `estimate()` call, the fastest of `reps`; equals `pre + fft + mid + post` |
| `pre` | everything before the FFT (for the filter banks: building the filters) |
| `fft` | the FFTs, or the convolution of the filter banks |
| `mid` | the main step of the method between the FFT and the peak search: multiplying spectra (filter banks), the matrix product (`block-decim`), the pseudo-spectrum from the autocorrelation matrix (`capon-*`, `music`, where almost all their time goes) |
| `post` | peak search and refinement |
| `order` | matrix order of `capon-burg`, `capon-sample` and `music` (only those rows) |
| `n_fine` | points of the fine grid of `capon-*`, `music` and `hierarchical` (only those rows) |
| `skipped` | instead of the times: why the method cannot run on this grid or `n` |

A stage the method does not have is `0.0` (for example `mid` of `czt`).

### Notes

- A band narrower than the FFT bin spacing `fs/N` holds no bin, so `fft-unpadded` and the methods built on it
  (`parabolic-interp`, `three-bin-interp`, `hierarchical`, `dtft-newton`, `capon-*`, `music`) are reported as `skipped`. Use a wider
  band or a larger `n`. For a table over several `n`, the full band (`f_min=0`, `f_max=10000`) works for all of them,
  but the filter banks are then much slower.
- A method that cannot run is reported in its row and the run goes on; a bad grid or signals stop it before the start.
- The numbers depend on the machine and on the load; compare runs made on the same machine with the same `workers` and
  BLAS threads.

# cafest API

## Quick start

```python
import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

pair = generate(SignalSpec(shift=2345.6, snr_db=10.0), seed=1)   # test signals: pair.ref, pair.rx
grid = GridSpec(fs=600e3, f_min=0.0, f_max=10e3, df=1.0)          # frequencies to search, Hz

print(cafest.estimate("czt", pair.ref, pair.rx, grid).f_hat)           # 2346.0 (grid step 1 Hz)
print(cafest.estimate("hierarchical", pair.ref, pair.rx, grid).f_hat)  # about 2345.5 (refined)
```

## `cafest.estimate`

```
estimate(method, s1, s2, grid, *, mode="A", lags=None, keep_caf=False, **params) -> Result
```

| argument | meaning |
|---|---|
| `method` | method name, see below (`cafest.list_methods()` returns all) |
| `s1`, `s2` | reference and received signal, 1-D |
| `grid` | `GridSpec(fs, f_min, f_max, df)`: sampling rate and frequency grid in Hz, both ends included |
| `mode` | `"A"`: delay known, `s1` and `s2` have equal length (for a known lag pass `s2[lag:lag + len(s1)]`). `"B"`: delay unknown, search over `lags` |
| `lags` | mode B: `(lo, hi)`, window of integer lags |
| `keep_caf` | keep the computed CAF in `Result.caf` |
| `**params` | method parameters (below) |

Sign convention: `A(tau, f) = sum_k s2[k + tau] * conj(s1[k]) * exp(-2j*pi*f*k/fs)`, so a positive shift of `s2` gives a positive `f_hat`; `s2` is zero-extended outside `[0, len(s2))`. Inputs are converted to `complex128`.

## `Result`

| field | meaning |
|---|---|
| `f_hat` | estimated frequency shift, Hz |
| `tau_hat` | mode B: lag of the maximum; mode A: `None` |
| `caf` | the CAF if `keep_caf=True`: `(F,)` in mode A, `(n_lags, F)` in mode B; its frequency axis depends on the method |
| `diagnostics` | service information about the run (stage times, call counts, mode); keys: `help(cafest.Result)` |

## Methods

| name | modes | main parameters |
|---|---|---|
| `fft-unpadded` | A, B | `k`: sum `k` consecutive samples of the product (default 1: none) |
| `fft-zeropad` | A, B | needs `fs/df` integer and `f_min` a multiple of `df` |
| `czt` | A, B | |
| `filterbank-overlap-save` | A, B | `c`: section length factor (default 2) |
| `filterbank-scipy` | A, B | |
| `block-decim` | A, B | `d`: decimation (default 8, `d=1` is exact); grid rules: `help(cafest.methods.block_decim.block_decim)` |
| `parabolic-interp` | A (B: two-stage) | `base`: `fft-unpadded`, `fft-zeropad` or `czt` |
| `three-bin-interp` | A (B: two-stage) | `variant`: `jacobsen`, `candan`, `logparabola` |
| `hierarchical` | A (B: two-stage) | `coarse`, `fine`, `halfwidth_hz`, `step_hz` |
| `capon-burg` | A (B: two-stage) | `order` or `order_frac` |
| `capon-sample` | A (B: two-stage) | `order` or `order_frac` |
| `music` | A (B: two-stage) | `order`, `q`, `driver` (`svd` or `eigh`) |

`fft-zeropad`, `czt`, `filterbank-*` and `block-decim` give the CAF on the grid, so their accuracy is limited by `df`. `fft-unpadded` is the coarse spectrum (bins `fs/N` wide) that the refiners start from; the refiners (the last six) locate the peak between bins. Two-stage: in mode B the method first finds the lag with a coarse `fft-unpadded` search over `lags`, then refines at that lag. What each method does and its known biases: [OVERVIEW.md](OVERVIEW.md).

Errors: an unknown method raises `KeyError`; wrong shapes, lags outside `[-(M-1), N-1]` or a grid the method cannot use raise `ValueError`.

## Other tools

Details are in the docstrings (`help(...)`).

- `cafest.core.signals`: `SignalSpec`, `generate(spec, seed)`: test signal pairs with noise at a given SNR.
- `cafest.core.crlb`: Cramér–Rao bounds for the frequency of a tone.
- `cafest.core.config`: `load_config(path)`: experiment description from YAML.
- `cafest.core.backend`: `configure(workers=N)`: FFT threads.
- `cafest.build_info()`, `cafest.run_metadata()`: environment record for experiment results.
- `cafest.CONTRACT_VERSION`: version of the public interface.

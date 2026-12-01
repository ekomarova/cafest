# cafest API

A runnable example is in the [README](../README.md).

## `cafest.estimate`

```
estimate(method, ref, rx, grid, *, lags=None, keep_caf=False, **params) -> Result
```

| argument | meaning |
|---|---|
| `method` | method name, see below (`cafest.list_methods()` returns all) |
| `ref`, `rx` | reference and received signal, 1-D |
| `grid` | `GridSpec(fs, f_min, f_max, df)`: sampling rate and frequency grid in Hz, both ends included |
| `lags` | `None`: the delay is known, `ref` and `rx` have equal length and are aligned (for a known lag pass `rx[lag:lag + len(ref)]`). `(lo, hi)`: the delay is unknown, search the window of integer lags; `rx` may be longer than `ref` |
| `keep_caf` | keep the computed CAF in `Result.caf` |
| `**params` | method parameters (below) |

## `GridSpec`

```
GridSpec(fs, f_min, f_max, df)
```

| field | meaning |
|---|---|
| `fs` | sampling rate of `ref` and `rx`, Hz. The only place the rate is given: if it differs from the real one, the result is in wrong Hz and no error is raised |
| `f_min`, `f_max` | band to search, Hz |
| `df` | grid step, Hz; the methods that return the CAF on the grid cannot be more accurate than this step |

The grid points are `f_min, f_min + df, ..., f_max`, both ends included, so `(f_max - f_min) / df` must be an integer.

`GridSpec(...)` raises `ValueError` if a number is NaN or infinite, if `fs` or `df` is not positive, or if `f_min > f_max` (`f_min == f_max` is a grid of one point). The integer checks of `(f_max - f_min) / df` and `fs / df` are made only by the methods that need them (for example `fft-zeropad` needs `fs/df` to be an integer; see the table of methods below).

Sign convention: `A(tau, f) = sum_k rx[k + tau] * conj(ref[k]) * exp(-2j*pi*f*k/fs)`, so a positive shift of `rx` gives a positive `f_hat`; `rx` is zero-extended outside `[0, len(rx))`. Inputs are converted to `complex128`.

Signal model: `rx` is `ref` delayed and shifted by one constant `f`, plus noise. Not modelled: time-axis scaling (wideband Doppler), a drifting shift, several shifts; see [OVERVIEW.md](OVERVIEW.md).

## `Result`

| field | meaning |
|---|---|
| `f_hat` | estimated frequency shift, Hz |
| `tau_hat` | lag of the maximum when `lags` is given, otherwise `None` |
| `caf` | the CAF if `keep_caf=True`: `(F,)` without `lags`, `(n_lags, F)` with `lags`; its frequency axis depends on the method |
| `diagnostics` | service information about the run (stage times); keys: `help(cafest.Result)` |

## Methods

| name | with `lags` | main parameters |
|---|---|---|
| `fft-unpadded` | searches the window | `k`: sum `k` consecutive samples of the product (default 1: none) |
| `fft-zeropad` | searches the window | needs `fs/df` integer and `f_min` a multiple of `df` |
| `czt` | searches the window | |
| `filterbank-overlap-save` | searches the window | `c`: section length factor (default 2) |
| `filterbank-scipy` | searches the window | |
| `block-decim` | searches the window | `d`: decimation (default 8, `d=1` is exact); grid rules: `help(cafest.methods.block_decim.block_decim)` |
| `parabolic-interp` | two-stage | `base`: `fft-unpadded`, `fft-zeropad` or `czt` |
| `three-bin-interp` | two-stage | `variant`: `jacobsen`, `candan`, `logparabola` |
| `hierarchical` | two-stage | `coarse`, `fine`, `halfwidth_hz`, `step_hz` |
| `dtft-newton` | two-stage | `k`, `tol_hz` (default 1e-6), `max_iter` (default 20) |
| `capon-burg` | two-stage | `order` or `order_frac` |
| `capon-sample` | two-stage | `order` or `order_frac` |
| `music` | two-stage | `order`, `q`, `driver` (`svd` or `eigh`) |

Two-stage: with `lags` the method first finds the lag with a coarse `fft-unpadded` search over `lags`, then refines at that lag (`help(cafest.estimate)`). What each method does and its known biases: [OVERVIEW.md](OVERVIEW.md). The parameters of `capon-burg`, `capon-sample` and `music`, including the memory limit `max_fine_bytes` for a fine grid that is too large, are in the docstrings of `cafest.methods.capon_music.capon_burg`, `capon_sample` and `music`.

Errors: an unknown method raises `KeyError`; wrong shapes, NaN or inf or all zeros in `ref` or `rx` (the CAF of an all-zero signal is zero everywhere and has no peak), lags outside `[-(M-1), N-1]` or a grid the method cannot use raise `ValueError`.

## Other tools

Details are in the docstrings (`help(...)`).

- `cafest.signals`: `SignalSpec`, `generate(spec, seed)`: test signal pairs (`msk`, `psk2`, `psk4`, `qam16`) with noise at a given SNR; a seed reproduces a pair.
- `cafest.crlb`: Cramér–Rao bounds for the frequency of a tone.

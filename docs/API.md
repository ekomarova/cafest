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

All four numbers are in Hz. The grid points are `f_min, f_min + df, ..., f_max` (both ends included, so `(f_max - f_min) / df` must be an integer).

`GridSpec(...)` raises `ValueError` if a number is NaN or infinite, if `fs` or `df` is not positive, or if `f_min > f_max` (`f_min == f_max` is a grid of one point). Whether `(f_max - f_min) / df` and `fs / df` are integers is checked only by the methods that need it.

| field | meaning |
|---|---|
| `fs` | sampling rate of `ref` and `rx` |
| `f_min`, `f_max` | band to search |
| `df` | step of the grid; the methods that return the CAF on the grid cannot be more accurate than this step |

`estimate` has no separate sampling-rate argument: `grid.fs` is the only place it is given. It must equal the real sampling rate of your signals; otherwise the result is in wrong Hz and no error is raised. Some methods restrict the grid (for example `fft-zeropad` needs `fs/df` to be an integer); see the table of methods below.

Sign convention: `A(tau, f) = sum_k rx[k + tau] * conj(ref[k]) * exp(-2j*pi*f*k/fs)`, so a positive shift of `rx` gives a positive `f_hat`; `rx` is zero-extended outside `[0, len(rx))`. Inputs are converted to `complex128`.

Signal model: `rx` is `ref` delayed and shifted by one constant `f`, plus noise. The bandwidth does not matter; scaling of the time axis (wideband Doppler), a drifting shift and several shifts are not modelled, see [OVERVIEW.md](OVERVIEW.md).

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

`capon-burg`, `capon-sample` and `music` raise `ValueError` for an `order` larger than the signal and for a fine grid whose arrays would need more than 1 GiB (order x fine-grid points x 16 bytes). This happens on very short signals, whose coarse bin `fs/N` is wide, and on long signals with a large `order`. Change the limit for one call with the argument `max_fine_bytes` (bytes, `math.inf` removes it), or for all calls by assigning `cafest.methods.capon_music.MAX_FINE_BYTES` (the default of the argument).

`fft-zeropad`, `czt`, `filterbank-*` and `block-decim` give the CAF on the grid, so their accuracy is limited by `df`. `fft-unpadded` is the coarse spectrum (bins `fs/N` wide) that the refiners start from; the refiners (the last seven) locate the peak between bins. Two-stage: with `lags` the method first finds the lag with a coarse `fft-unpadded` search over `lags`, then refines at that lag. What each method does and its known biases: [OVERVIEW.md](OVERVIEW.md).

Errors: an unknown method raises `KeyError`; wrong shapes, NaN or inf or all zeros in `ref` or `rx` (the CAF of an all-zero signal is zero everywhere and has no peak), lags outside `[-(M-1), N-1]` or a grid the method cannot use raise `ValueError`.

## Other tools

Details are in the docstrings (`help(...)`).

- `cafest.signals`: `SignalSpec`, `generate(spec, seed)`: test signal pairs with noise at a given SNR.
- `cafest.crlb`: Cramér–Rao bounds for the frequency of a tone.

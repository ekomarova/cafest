# cafest API

A runnable example is in the [README](../README.md).

## `cafest.estimate`

```
estimate(method, ref, rx, grid, *, mode="known_delay", lags=None, keep_caf=False, **params) -> Result
```

| argument | meaning |
|---|---|
| `method` | method name, see below (`cafest.list_methods()` returns all) |
| `ref`, `rx` | reference and received signal, 1-D |
| `grid` | `GridSpec(fs, f_min, f_max, df)`: sampling rate and frequency grid in Hz, both ends included |
| `mode` | `"known_delay"`: delay known, `ref` and `rx` have equal length (for a known lag pass `rx[lag:lag + len(ref)]`). `"unknown_delay"`: delay unknown, search over `lags` |
| `lags` | `unknown_delay` mode: `(lo, hi)`, window of integer lags |
| `keep_caf` | keep the computed CAF in `Result.caf` |
| `**params` | method parameters (below) |

Sign convention: `A(tau, f) = sum_k rx[k + tau] * conj(ref[k]) * exp(-2j*pi*f*k/fs)`, so a positive shift of `rx` gives a positive `f_hat`; `rx` is zero-extended outside `[0, len(rx))`. Inputs are converted to `complex128`.

## `Result`

| field | meaning |
|---|---|
| `f_hat` | estimated frequency shift, Hz |
| `tau_hat` | `unknown_delay` mode: lag of the maximum; `known_delay` mode: `None` |
| `caf` | the CAF if `keep_caf=True`: `(F,)` in `known_delay` mode, `(n_lags, F)` in `unknown_delay` mode; its frequency axis depends on the method |
| `diagnostics` | service information about the run (stage times, call counts, mode); keys: `help(cafest.Result)` |

## Methods

| name | modes (`known_delay`, `unknown_delay`) | main parameters |
|---|---|---|
| `fft-unpadded` | both | `k`: sum `k` consecutive samples of the product (default 1: none) |
| `fft-zeropad` | both | needs `fs/df` integer and `f_min` a multiple of `df` |
| `czt` | both | |
| `filterbank-overlap-save` | both | `c`: section length factor (default 2) |
| `filterbank-scipy` | both | |
| `block-decim` | both | `d`: decimation (default 8, `d=1` is exact); grid rules: `help(cafest.methods.block_decim.block_decim)` |
| `parabolic-interp` | `known_delay`; `unknown_delay` as two-stage | `base`: `fft-unpadded`, `fft-zeropad` or `czt` |
| `three-bin-interp` | `known_delay`; `unknown_delay` as two-stage | `variant`: `jacobsen`, `candan`, `logparabola` |
| `hierarchical` | `known_delay`; `unknown_delay` as two-stage | `coarse`, `fine`, `halfwidth_hz`, `step_hz` |
| `capon-burg` | `known_delay`; `unknown_delay` as two-stage | `order` or `order_frac` |
| `capon-sample` | `known_delay`; `unknown_delay` as two-stage | `order` or `order_frac` |
| `music` | `known_delay`; `unknown_delay` as two-stage | `order`, `q`, `driver` (`svd` or `eigh`) |

`fft-zeropad`, `czt`, `filterbank-*` and `block-decim` give the CAF on the grid, so their accuracy is limited by `df`. `fft-unpadded` is the coarse spectrum (bins `fs/N` wide) that the refiners start from; the refiners (the last six) locate the peak between bins. Two-stage: in `unknown_delay` mode the method first finds the lag with a coarse `fft-unpadded` search over `lags`, then refines at that lag. What each method does and its known biases: [OVERVIEW.md](OVERVIEW.md).

Errors: an unknown method raises `KeyError`; wrong shapes, lags outside `[-(M-1), N-1]` or a grid the method cannot use raise `ValueError`.

## Other tools

Details are in the docstrings (`help(...)`).

- `cafest.core.signals`: `SignalSpec`, `generate(spec, seed)`: test signal pairs with noise at a given SNR.
- `cafest.core.crlb`: Cramér–Rao bounds for the frequency of a tone.
- `cafest.core.config`: `load_config(path)`: experiment description from YAML.
- `cafest.core.backend`: `configure(workers=N)`: FFT threads.
- `cafest.build_info()`, `cafest.run_metadata()`: environment record for experiment results.
- `cafest.CONTRACT_VERSION`: version of the public interface.

# cafest API

`cafest` estimates the frequency shift (Doppler) between a reference signal and a received signal from their cross-ambiguity function (CAF).

## Quick start

```python
import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

pair = generate(SignalSpec(shift=2345.6, snr_db=10.0), seed=1)   # test signals: pair.ref, pair.rx
grid = GridSpec(fs=600e3, f_min=0.0, f_max=10e3, df=1.0)          # frequencies to search, Hz

res = cafest.estimate("czt", pair.ref, pair.rx, grid)
print(res.f_hat)                                                  # 2346.0 (grid step 1 Hz)

res = cafest.estimate("hierarchical", pair.ref, pair.rx, grid)    # refined estimate
print(res.f_hat)                                                  # about 2345.5
```

## `cafest.estimate`

```
estimate(method, s1, s2, grid, *, mode="A", lags=None, keep_caf=False, **params) -> Result
```

| argument | meaning |
|---|---|
| `method` | method name, see the table below (`cafest.list_methods()` returns all) |
| `s1` | reference (template), 1-D |
| `s2` | received signal, 1-D |
| `grid` | `GridSpec(fs, f_min, f_max, df)`: sampling rate and the frequency grid, both ends included |
| `mode` | `"A"`: delay known, `s1` and `s2` have equal length; if the lag is known and `s2` is longer, pass the aligned segment `s2[lag:lag + len(s1)]`. `"B"`: delay unknown, search over `lags` |
| `lags` | mode B: `(lo, hi)`, window of integer lags |
| `keep_caf` | keep the computed CAF in `Result.caf` |
| `**params` | method parameters (below) |

Inputs are converted to `complex128` C-contiguous (`diagnostics["input_copied"]` is `True` if a copy was made). Sign convention: `A(tau, f) = sum_k s2[k + tau] * conj(s1[k]) * exp(-2j*pi*f*k/fs)`, so a positive shift of `s2` gives a positive `f_hat`. `s2` is zero-extended outside `[0, len(s2))`.

Grid: `f_k = f_min + k*df`, both ends included. `fft-zeropad` needs `fs/df` integer and `f_min` a multiple of `df`; `block-decim` has its own rules (below); `czt`, `filterbank-*` and `hierarchical` have no such restrictions.

## `Result`

| field | meaning |
|---|---|
| `f_hat` | estimated frequency shift, Hz |
| `tau_hat` | mode B: lag of the maximum; mode A: `None` |
| `caf` | the CAF if `keep_caf=True`: shape `(F,)` in mode A, `(n_lags, F)` in mode B. The frequency axis is the grid for the methods that compute the CAF on it; `fft-unpadded`, `parabolic-interp` and `three-bin-interp` return it on their own coarse band, `hierarchical`, `capon-burg`, `capon-sample` and `music` on the fine local grid around the peak |
| `diagnostics` | dict, see below |

### Diagnostics

Always present:

| key | meaning |
|---|---|
| `implementation` | `library` or `package`, see the methods section |
| `mode` | `"A"` or `"B"` |
| `input_copied` | whether the inputs were copied to `complex128` C-contiguous |
| `stage_time` | seconds per stage: `pre`, `fft`, `mid`, `post` |
| `backend_counts` | `fft_calls`, `fft_lengths` (list of `(n, batch, fwd or inv)`), `czt_calls`, `oaconv_calls`, `svd_calls`, `eigh_calls`, `solve_calls`, `matmul_calls` |

Mode B adds `lags`, `n_lags` and `caf_bytes` (size of the CAF array). Two-stage methods add `two_stage=True`, `coarse_f_hat` and `coarse_tau`. Methods add their own keys (for example `nfft`, `n_blocks`, `order`, `d`). Peak memory is reported only through `caf_bytes` and the method keys (workspace sizes).

## Methods

| name | what it does | modes | main parameters |
|---|---|---|---|
| `fft-unpadded` | FFT of the product without zero padding | A, B | `k`: block-summation window, `k` consecutive samples of the product are summed (default 1: none) |
| `fft-zeropad` | FFT with zero padding to the grid step; needs `fs/df` integer | A, B | |
| `czt` | chirp z-transform on the grid band | A, B | |
| `filterbank-overlap-save` | filter bank + overlap-save convolution | A, B | `c`: section length factor (default 2) |
| `filterbank-scipy` | filter bank + `scipy.signal.oaconvolve` | A, B | |
| `block-decim` | block-decimated CAF; grid rules below | A, B | `d`: decimation (default 8, `d=1` is the exact CAF) |
| `parabolic-interp` | parabolic interpolation of the peak of a coarse method | A (B: two-stage) | `base`: `fft-unpadded`, `fft-zeropad` or `czt` |
| `three-bin-interp` | three-bin interpolation of the unpadded spectrum | A (B: two-stage) | `variant`: `jacobsen`, `candan`, `logparabola` |
| `hierarchical` | coarse search, then a fine search in a narrow band | A (B: two-stage) | `coarse`, `fine`, `halfwidth_hz`, `step_hz` |
| `capon-burg` | Capon spectrum (Burg AR model) around the coarse peak | A (B: two-stage) | `order` or `order_frac` |
| `capon-sample` | Capon spectrum (sample autocorrelation matrix) | A (B: two-stage) | `order` or `order_frac` |
| `music` | MUSIC around the coarse peak | A (B: two-stage) | `order`, `q`, `driver` (`svd` or `eigh`) |

`diagnostics["implementation"]` tells who implements a method: `library` for the methods that are a library call (`fft-unpadded` with `k = 1`, `fft-zeropad`, `czt`), `package` for the methods whose algorithm is written in this package (these may call library routines such as FFT or SVD inside).

Two-stage means: in mode B the method first finds the lag with a coarse `fft-unpadded` search over `lags`, then refines at that lag.

The first six methods give the CAF on the grid, so their accuracy is limited by `df`. The others refine the peak between grid nodes.

## Other tools

- `cafest.core.signals`: `SignalSpec`, `generate(spec, seed)` produce test signal pairs (`msk`, `psk2`, `psk4`, `qam16`) with noise at a given SNR.
- `cafest.core.crlb`: Cramér–Rao bounds for the frequency of a tone and for the cross-correlation estimator.
- `cafest.core.config.load_config("configs/default.yaml")`: experiment description (signal, grid, methods and their parameters) from YAML. Top-level keys: `reps`, `shift_range_hz`, `signal` (`modulation`, `fs`, `bitrate`, `n`, `f0`, `snr_db`, `noisy`), `grid` (`f_min`, `f_max`, `df`), `refine` (`step_hz`, `halfwidth_hz`, `halfwidth_min_bins`, `code_variant_points`), `mode_b` (`lag_window`, `mem_budget_mb`), `backend` (`workers`), `methods` (list of `{name, params}`). Unknown keys are errors. The refinement half-window is `max(halfwidth_hz, halfwidth_min_bins * coarse bin)`.
- `cafest.core.backend.configure(workers=N)`: number of FFT threads. All FFT, CZT, `oaconvolve`, SVD, `eigh`, solve and matmul calls go through `cafest.core.backend` (`complex128`, C-contiguous), which keeps the counters in `diagnostics`. BLAS threads (Accelerate on macOS) are set only through `VECLIB_MAXIMUM_THREADS` before the process starts.
- `cafest.build_info()`, `cafest.run_metadata()`: build type, library versions, chip, cores, threads, git commit; for recording with experiment results.
- `cafest.CONTRACT_VERSION`: version of the public interface. A change of the call, the result, the diagnostics keys, the config keys or the method registry bumps it together with `tests/contract_v1.json`.

Randomness in the test signals goes only through `np.random.SeedSequence.spawn` (symbols, noise of the reference, noise of the received signal), so a seed reproduces a pair exactly.

## Grid rules of `block-decim`

With decimation `d` the FFT of the block sums has `L' = fs/(d*df)` points. The grid must satisfy:

- `fs/(d*df)` is an integer (not `fs/df`);
- `fs/(d*df) >= floor(len(s1)/d)`: `df` is not coarser than the decimated resolution;
- `f_min` is a multiple of `df`;
- the whole band lies inside `[-fs/(2d), fs/(2d)]`, otherwise the method refuses it (aliasing after decimation).

The peak is attenuated by `sin(pi f d/fs) / (d sin(pi f/fs))` at the frequency `f` of the tone, so large `d` suits only small shifts.

## Known behaviours

Properties of the methods found in the sanity tests (`tests/sanity/`). None of them is a defect; they matter when choosing parameters.

- **Lag bias of the plain CAF (mode B).** The CAF is the plain sum over the overlap of `s1` and zero-extended `s2`. A lag with a longer overlap adds terms, so for short, strongly oversampled signals (MSK at 62.5 samples per bit, N = 2000) the maximum can fall one sample towards lag 0: for a delay of 7, `tau_hat` was 6. PSK2 does not show it. It disappears when `s2` is long enough that the whole of `s1` overlaps at every lag in the window.
- **Refiners pick the lag with the unpadded coarse stage.** For MSK with a shift between FFT bins the lag curve of that stage is flat (0.65% over 2 samples at 26 samples per bit) and scalloping moves its maximum: `tau_hat` can be 2 samples off, and the refined frequency is then taken at that lag. The grid methods (`fft-zeropad`, `czt`, `filterbank-*`, `block-decim`) find the lag from the fine grid.
- **`parabolic-interp` on the unpadded spectrum** is biased: up to 0.234 bin without noise (rectangular window). On a fine grid (`fft-zeropad`/`czt` base, step much smaller than the main lobe) the bias is negligible.
- **`three-bin-interp`:** `jacobsen` and `candan` assume a tone that fills the whole frame; their error is below 5e-6 bin then, but about 0.006 bin when the tone covers 96% of the frame and 0.14 bin at 75%. `logparabola` is exact only for a Gaussian peak: on a rectangular-window spectrum it is biased by up to 0.166 bin, and on a tone exactly on a bin it divides rounding noise (offset up to 0.01 bin).
- **`capon-burg`, `capon-sample`, `music`** use the autocorrelation of one record. Two tones half a resolution cell apart (0.5 fs/N) are not resolved at N = 256, 30 dB (orders 24-128); with the exact covariance `music` would resolve them.
- **`signals.generate(spec, seed)`:** pass an int or a list as `seed`. A `SeedSequence` object is advanced by the call, so reusing one object gives different symbols.

## Errors

An unknown method raises `KeyError`. Wrong shapes, lags outside `[-(M-1), N-1]` and grids that a method cannot use (for example `fs/df` not an integer for `fft-zeropad`, `fs/(d*df)` not an integer or a band beyond `fs/(2d)` for `block-decim`) raise `ValueError`.
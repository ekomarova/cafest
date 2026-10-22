# cafest: overview

`cafest` is a Python package with a C++ extension for estimating the frequency shift (Doppler) between two signals from their cross-ambiguity function (CAF). It contains twelve estimation methods (FFT, chirp z-transform, filter bank, block decimation, interpolation, Capon, MUSIC and a hierarchical search), a signal generator, Cramér–Rao bounds and a YAML-driven experiment configuration. The call interface is described in [API.md](API.md).

## What it does

Given a reference signal `ref` and a received signal `rx` that is a shifted, noisy copy of it, `cafest` estimates the frequency shift in Hz. It evaluates the cross-ambiguity function, the correlation of the two signals over frequency (and, if the delay is unknown, over delay), and takes its maximum. The methods differ in how the function is computed and how precisely the maximum is located:

- **Direct computation on the grid** (`fft-unpadded`, `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim`): the function is computed at every grid frequency and the largest value is taken. The accuracy is limited by the grid step.
- **Refinement** (`parabolic-interp`, `three-bin-interp`, `capon-burg`, `capon-sample`, `music`, `hierarchical`): a coarse estimate is found first, then the peak is located between grid nodes by interpolation or by a spectral estimator in a narrow band around it.

## Where each method comes from

- **Author's** methods are the author's own development, implemented in this package.
- **Classical** and **published** methods are known algorithms; the reference number points to the source.
- "Implemented here" means the algorithm is written in this package. "Libraries" means the heavy numerical step is a SciPy or NumPy call. All such calls (FFT, chirp z-transform, convolution, SVD, linear solves) go through one module, `core/backend.py`, so the split is visible in one place.

| method | origin | implemented here | libraries |
|---|---|---|---|
| `filterbank-overlap-save` | **Author's**: CAF as a bank of filters over frequency, evaluated by sectioned (overlap-save) convolution | the filter bank (C++), splitting into overlapping sections, combining the results | FFT (`scipy.fft`) |
| `filterbank-scipy` | **Author's** filter-bank algorithm with a ready-made convolution | the filter bank (C++) | convolution (`scipy.signal.oaconvolve`) |
| `fft-unpadded` | Classical: spectrum of the product `rx * conj(ref)` | summing the product over blocks of `k` samples, peak search | FFT (`scipy.fft`) |
| `fft-zeropad` | Standard: FFT with zero padding to the grid step | | the whole method (`scipy.fft`) |
| `czt` | Standard: chirp z-transform in a band [7] | | the whole method (`scipy.signal.czt`) |
| `block-decim` | Published [1] | block sums, FFT of the sums, matrix product for all lags | FFT, matrix product |
| `parabolic-interp` | Classical: parabola through three points | the parabola | the coarse spectrum (`fft-unpadded`, `fft-zeropad` or `czt`) |
| `three-bin-interp` | Published [4, 5]: Jacobsen, Candan and log-parabola formulas | the formulas | the coarse spectrum (`fft-unpadded`) |
| `hierarchical` | Published idea [6]: coarse search, then a fine search in a narrow band | the two-stage logic | the two stages are other methods of this table |
| `capon-burg` | Classical: Capon spectrum [2] with a Burg autoregressive model [8, 9] | Burg model, Capon spectrum | linear algebra (`scipy.linalg`) |
| `capon-sample` | Classical: Capon spectrum [2] from the sample autocorrelation matrix | Capon spectrum | linear algebra (`scipy.linalg`) |
| `music` | Classical: MUSIC [3] | noise-subspace selection, MUSIC spectrum | SVD or eigendecomposition (`scipy.linalg`) |

`filterbank-overlap-save` and `filterbank-scipy` run the same filter-bank algorithm. They differ only in the convolution: sectioned convolution written here against SciPy's ready-made one.

### References

1. A. Loginov, P. Marychev, I. Morozov, M. Fidelman, *Izv. vuzov. Povolzhsky region, Tech. sci.*, 2013, No. 3 (27), pp. 62-74 (block decimation of the cross-ambiguity function).
2. J. Capon, "High-resolution frequency-wavenumber spectrum analysis", *Proc. IEEE* 57(8), 1969.
3. R. Schmidt, "Multiple emitter location and signal parameter estimation", *IEEE Trans. Antennas Propag.* 34(3), 1986.
4. E. Jacobsen, P. Kootsookos, "Fast, accurate frequency estimators", *IEEE Signal Process. Mag.* 24(3), 2007.
5. C. Candan, "A method for fine resolution frequency estimation from three DFT samples", *IEEE Signal Process. Lett.* 18(6), 2011.
6. Grin, Ershov, Morozov, *Izv. vuzov. Radiofizika*, 2019 (two-stage search with refinement at a fixed lag).
7. L. Rabiner, R. Schafer, C. Rader, "The chirp z-transform algorithm and its application", *Bell Syst. Tech. J.* 48(5), 1969.
8. J. Burg, "Maximum entropy spectral analysis", 37th Meeting of the Society of Exploration Geophysicists, 1967.
9. B. Musicus, "Fast MLM power spectrum estimation from uniformly spaced correlations", *IEEE Trans. Acoust., Speech, Signal Process.* 33(5), 1985.

## How test data is generated

`cafest.core.signals.generate(SignalSpec(...), seed)` returns a pair `ref`, `rx`:

1. **Reference.** A complex baseband signal with a carrier (default `fs` = 600 kHz, carrier 30 kHz, 9600 bit/s, 10000 samples) and random data symbols. Modulations: `msk`, `psk2`, `psk4`, `qam16`.
2. **Received signal.** The reference, optionally delayed (the delay may be fractional) and multiplied by `exp(j*2*pi*shift*n/fs)`, which applies the frequency shift.
3. **Noise.** Complex Gaussian noise whose power is set by the requested SNR in dB. With `noisy="rx"` only the received signal is noisy; with `noisy="both"` the reference is noisy too.
4. **Reproducibility.** Symbols and the two noise streams come from independent generators spawned from one `numpy.random.SeedSequence`, so the same seed always gives the same signals.

## Platform

Tested on Apple Silicon (macOS, arm64), CPU only, Python 3.12. Windows, Linux and GPU are not supported yet.

Dependencies: `numpy`, `scipy`, `pyyaml`. The C++ extension (filter-bank kernel) is built with CMake and pybind11 (C++17).

## Install and test

```
uv sync                # environment from uv.lock
uv pip install .       # builds the C++ extension
pytest                 # about 15 s; the tests marked slow are the Monte-Carlo ones
```

## Layout

| path | content |
|---|---|
| `src/cafest/core/` | API, grid, signal generator, Cramér–Rao bounds, config loader, FFT/CZT/linear-algebra backend |
| `src/cafest/methods/` | the estimation methods (one module per method) |
| `src/cpp/` | C++ kernel for the filter bank |
| `configs/default.yaml` | default experiment: signal, grid, methods and their parameters |
| `reference/` | slow reference implementations written straight from the definitions; used by the tests |
| `tests/` | test suite |
| `tools/` | scripts: `checks/` (architecture audit, API snapshot, environment report, sanitizer run), `experiments/` (accuracy studies and parameter scans), `benchmarks/` (timing and stage profiles) |

## What is checked

- All CAF methods (`fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` with `d=1`) give the same CAF as the direct sum from the definition.
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound by Monte-Carlo.
- Capon and MUSIC are checked against the independent `Spectrum` library (optional extra `validation`).
- The public interface is fixed by a snapshot test (`tests/contract_v1.json`).

## Known limitations

- `capon-burg` divides by the prediction-error power, so a noise-free pure tone gives a divide-by-zero warning; finite SNR is assumed.
- `capon-sample` and `music` with the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`).
- `fft-zeropad` and `block-decim` need `fs/df` to be an integer.

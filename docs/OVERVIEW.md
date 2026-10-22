# cafest: overview

`cafest` is a Python package with a C++ extension for estimating the frequency shift (Doppler) between two signals from their cross-ambiguity function (CAF). It contains twelve estimation methods (FFT, chirp z-transform, filter bank, block decimation, interpolation, Capon, MUSIC and a hierarchical search), a signal generator, Cramér–Rao bounds and a YAML-driven experiment configuration. The call interface is described in [API.md](API.md).

## What it does

Given a reference signal `ref` and a received signal `rx` that is a shifted, noisy copy of it, `cafest` estimates the frequency shift in Hz. It evaluates the cross-ambiguity function, the correlation of the two signals over frequency (and, if the delay is unknown, over delay), and takes its maximum. The methods differ in how the function is computed and how precisely the maximum is located:

- **Direct computation on the grid** (`fft-unpadded`, `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim`): the function is computed at every grid frequency and the largest value is taken. The accuracy is limited by the grid step.
- **Refinement** (`parabolic-interp`, `three-bin-interp`, `capon-burg`, `capon-sample`, `music`, `hierarchical`): a coarse estimate is found first, then the peak is located between grid nodes by interpolation or by a spectral estimator in a narrow band around it.

## Where each method comes from

- **Own implementation** means the code is written in this package; it does not mean a new idea. Where a method is a known approach, the source is cited.
- **Classical** and **published** methods are known algorithms; the numbers point to the references below.
- "Implemented here" means the algorithm is written in this package. "Libraries" means the heavy numerical step is a call into SciPy [15] or NumPy [16]. All such calls (FFT, chirp z-transform, convolution, SVD, linear solves, matrix products) go through one module, `core/backend.py`, so the split is visible in one place.
- The peak search (the maximum of |A| over the grid) is shared by all methods (`core/peak.py`) and is not listed per method.

| method | origin | implemented here | libraries |
|---|---|---|---|
| `filterbank-overlap-save` | **Own implementation** of the filter-bank CAF (a known approach, see [1] and the works cited there); the evaluation by sectioned (overlap-save) convolution, with the section spectra computed once and shared by all filters, was not found in [1] or in the works of Grin' [6, 11]; Stein (1981) [10], Auslander (1988) and Yatrakis (2005, a review of CAF computation) were not checked (see Related software) | the filter bank (C++), splitting into overlapping sections, combining the results | FFT (`scipy.fft`) |
| `filterbank-scipy` | **Own implementation** of the same filter-bank CAF, with a ready-made convolution | the filter bank (C++) | convolution (`scipy.signal.oaconvolve`, overlap-add) |
| `fft-unpadded` | Classical: spectrum of the product `rx * conj(ref)` | optional summation of the product over consecutive blocks of `k` samples (`k = 1`: none) | FFT (`scipy.fft`) |
| `fft-zeropad` | Standard: FFT with zero padding to the grid step | | the whole method (`scipy.fft`) |
| `czt` | Standard: chirp z-transform in a band [7] | | the whole method (`scipy.signal.czt`) |
| `block-decim` | Published [1], after Stein [10] and Auslander (as cited in [1]) | block sums of the product for all lags and the rearrangement of the matrix diagonals | FFT of the block sums (`scipy.fft`), matrix product (BLAS) |
| `parabolic-interp` | Classical: parabola through three points | the parabola | the coarse spectrum (`fft-unpadded`, `fft-zeropad` or `czt`) |
| `three-bin-interp` | Published [4, 5] (Jacobsen, Candan) and the classical log-parabola formula | the formulas | the coarse spectrum (`fft-unpadded`) |
| `hierarchical` | Two-stage refinement published in [11, sec. 2.4] (see also [6]); not claimed as a contribution | the two-stage logic | the two stages are other methods of this table |
| `capon-burg` | Classical: Capon spectrum [2] with a Burg autoregressive model [8, 9] | Burg model, Capon spectrum | linear algebra (`scipy.linalg`) |
| `capon-sample` | Classical: Capon spectrum [2] from the sample autocorrelation matrix | Capon spectrum | linear algebra (`scipy.linalg`) |
| `music` | Classical: MUSIC [3] | noise-subspace selection, MUSIC spectrum | SVD or eigendecomposition (`scipy.linalg`) |

Notes:

- `filterbank-overlap-save` and `filterbank-scipy` run the same filter-bank algorithm. They differ only in the convolution: overlap-save written here, where the sections of `rx` are transformed once and reused for every filter, against SciPy's ready-made `oaconvolve`, which uses the overlap-add scheme.
- `fft-zeropad` is the naive baseline of the speed comparison: with `nfft = fs/df` it computes one FFT of that length per lag.
- `fft-unpadded` and `block-decim` use the same block sum of the product. `fft-unpadded` does it for one lag and takes the FFT without zero padding; `block-decim` does it for all lags at once and pads the FFT to the grid.
- `parabolic-interp` is biased on an unpadded (rectangular-window) spectrum: for a noise-free tone and `N = 500` the largest error is 0.23 bin. On a fine grid the error is negligible. This is a property of the method, not a defect of the code.
- `three-bin-interp`: the formulas were checked by independent derivation and numerical tests against Candan [5]; they were not checked against the original paper of Jacobsen and Kootsookos [4].
- `capon-burg` and `music` are cross-checked against Spectrum 0.10.0 [14]: with the same covariance matrix the MUSIC pseudo-spectra and the Capon (Burg) coefficients agree to numerical precision.

### References

1. A. A. Loginov, D. S. Marychev, O. A. Morozov, V. R. Fidelman, "Algorithm of Computing the Ambiguity Function in the Task of Simultaneous Estimation of Time-Frequency Parameters of Signals" (in Russian), *Izv. vuzov. Povolzhsky region. Tech. sci.*, 2013, No. 3 (27), pp. 62-74.
2. J. Capon, "High-resolution frequency-wavenumber spectrum analysis", *Proc. IEEE* 57(8), 1969, pp. 1408-1418.
3. R. O. Schmidt, "Multiple emitter location and signal parameter estimation", *IEEE Trans. Antennas Propag.* 34(3), 1986, pp. 276-280.
4. E. Jacobsen, P. Kootsookos, "Fast, accurate frequency estimators", *IEEE Signal Process. Mag.* 24(3), 2007, pp. 123-125.
5. C. Candan, "A method for fine resolution frequency estimation from three DFT samples", *IEEE Signal Process. Lett.* 18(6), 2011, pp. 351-354, doi:10.1109/LSP.2011.2136378.
6. I. V. Grin', R. A. Ershov, O. A. Morozov, "Modified algorithm for calculating the ambiguity function in the problem of estimating the mutual time delays of wideband signals", *Radiophys. Quantum Electron.* 62(10), 2020, pp. 694-699, doi:10.1007/s11141-020-10015-1. Russian original: *Izv. vuzov. Radiofizika* 62(10), 2019, pp. 779-786.
7. L. R. Rabiner, R. W. Schafer, C. M. Rader, "The chirp z-transform algorithm and its application", *Bell Syst. Tech. J.* 48(5), 1969, pp. 1249-1292.
8. J. P. Burg, "Maximum entropy spectral analysis", 37th Annual International Meeting of the Society of Exploration Geophysicists, Oklahoma City, 1967.
9. B. R. Musicus, "Fast MLM power spectrum estimation from uniformly spaced correlations", *IEEE Trans. Acoust., Speech, Signal Process.* ASSP-33, 1985, pp. 1333-1335, doi:10.1109/TASSP.1985.1164696.
10. S. Stein, "Algorithms for ambiguity function processing", *IEEE Trans. Acoust., Speech, Signal Process.* ASSP-29(3), 1981, pp. 588-599.
11. I. V. Grin', dissertation (in Russian), Lobachevsky State University of Nizhny Novgorod, 2023, sec. 2.4.
12. D. C. Rife, R. R. Boorstyn, "Single tone parameter estimation from discrete-time observations", *IEEE Trans. Inf. Theory* 20(5), 1974, pp. 591-598, doi:10.1109/TIT.1974.1055282.
13. S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. I: Estimation Theory*, Prentice Hall, 1993.
14. T. Cokelaer, J. Hasch, "'Spectrum': Spectral analysis in Python", *J. Open Source Softw.* 2(18), 348, 2017, doi:10.21105/joss.00348.
15. P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python", *Nat. Methods* 17, 2020, pp. 261-272.
16. C. R. Harris et al., "Array programming with NumPy", *Nature* 585, 2020, pp. 357-362.

Originals of [4], [10], [12], [13] and Auslander (1988) were not consulted; the formulas that depend on them (the Jacobsen formula, the tone bound) were verified by independent derivation and numerical tests.

### Related software

Open-source programs that compute a cross-ambiguity function (CAF) or a similar delay-Doppler surface were surveyed in October 2026 on GitHub; the survey is not exhaustive. We did not find a program that compares several CAF-based frequency-shift estimators on accuracy and speed, or that combines them with interpolation, Capon or MUSIC refinement of the peak.

- [GNSS-SDR](https://github.com/gnss-sdr/gnss-sdr): the acquisition stage (parallel code-phase search) is a CAF over Doppler and code phase. For every Doppler bin the input is multiplied by a complex exponential, transformed, multiplied by the spectrum of the local replica and transformed back.
- [pyapril](https://github.com/pyapril/pyapril): passive-radar detectors in Python: time-domain correlation, frequency-domain correlation with the Doppler shift applied as a shift of the reference spectrum, and a block-wise correlation followed by an FFT across the blocks.
- [caf_cookoff](https://github.com/Teque5/caf_cookoff): speed comparison of a filter-bank CAF implemented in Python, Rust and Go.
- [Spectrum](https://github.com/cokelaer/spectrum): Capon and MUSIC spectra [14]; used here for cross-checking.

## How test data is generated

`cafest.core.signals.generate(SignalSpec(...), seed)` returns a pair `ref`, `rx`:

1. **Reference.** A complex baseband signal with a carrier (default `fs` = 600 kHz, carrier 30 kHz, 9600 bit/s, 10000 samples) and random data symbols. Modulations: `msk`, `psk2`, `psk4`, `qam16`.
2. **Received signal.** The reference, optionally delayed (the delay may be fractional) and multiplied by `exp(j*2*pi*shift*n/fs)`, which applies the frequency shift.
3. **Noise.** Complex Gaussian noise whose power is set by the requested SNR in dB. With `noisy="rx"` only the received signal is noisy; with `noisy="both"` the reference is noisy too.
4. **Reproducibility.** Symbols and the two noise streams come from independent generators spawned from one `numpy.random.SeedSequence`, so the same seed always gives the same signals.

## Platform

Developed on Apple Silicon (macOS, arm64); built and tested in CI on Linux and Windows (x86-64). CPU only, Python 3.12. GPU is not supported yet.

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
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound [12, 13] by Monte-Carlo.
- Capon and MUSIC are checked against the independent `Spectrum` library [14] (optional extra `validation`).
- The public interface is fixed by a snapshot test (`tests/contract_v1.json`).

## Known limitations

- `capon-burg` divides by the prediction-error power, so a noise-free pure tone gives a divide-by-zero warning; finite SNR is assumed.
- `capon-sample` and `music` with the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`).
- `fft-zeropad` needs `fs/df` to be an integer; `block-decim` needs `fs/(d*df)` to be an integer, `df` not coarser than the decimated resolution, and a band inside `+-fs/(2d)` (see `docs/API.md`).

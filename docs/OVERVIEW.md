# cafest: overview

`cafest` is a Python package with a C++ extension for estimating the frequency shift (Doppler) between two signals from their cross-ambiguity function (CAF). It has twelve estimation methods, a signal generator, Cramér–Rao bounds and a YAML experiment configuration. The call interface is in [API.md](API.md).

## What it does

Given a reference signal `ref` and a received signal `rx` (a shifted, noisy copy of it), `cafest` estimates the frequency shift in Hz: it evaluates the CAF and takes its maximum. The methods differ in how the function is computed and how precisely the maximum is located:

- **Direct computation on the grid** (`fft-unpadded`, `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim`): the CAF is computed at every grid frequency. The accuracy is limited by the grid step.
- **Refinement** (`parabolic-interp`, `three-bin-interp`, `capon-burg`, `capon-sample`, `music`, `hierarchical`): a coarse estimate is found first, then the peak is located between grid nodes.

## Where each method comes from

"Own implementation" means the code is written in this package, not that the idea is new. "Libraries" means the heavy numerical step is a call into SciPy or NumPy; all such calls go through one module, `core/backend.py`. The peak search is shared (`core/peak.py`).

| method | origin | implemented here | libraries |
|---|---|---|---|
| `filterbank-overlap-save` | Own implementation of the filter-bank CAF. The filter-bank form is known [14, 15]. Evaluation by overlap-save convolution [16] with the section spectra computed once and shared by all filters was not found in the sources checked (see below) | the filter bank (C++), splitting into sections, combining the results | FFT (`scipy.fft`) |
| `filterbank-scipy` | Own implementation of the same filter bank with a ready-made convolution | the filter bank (C++) | `scipy.signal.oaconvolve` (overlap-add) |
| `fft-unpadded` | Classical: spectrum of `rx * conj(ref)` | optional sum over blocks of `k` samples (`k = 1`: none) | `scipy.fft` |
| `fft-zeropad` | Standard: FFT with zero padding to the grid step | | `scipy.fft` |
| `czt` | Standard: chirp z-transform in a band [7] | | `scipy.signal.czt` |
| `block-decim` | Published [1], after Stein [10] | block sums for all lags, rearrangement of the matrix diagonals | `scipy.fft`, matrix product (BLAS) |
| `parabolic-interp` | Classical: parabola through three points | the parabola | coarse spectrum from `fft-unpadded`, `fft-zeropad` or `czt` |
| `three-bin-interp` | Published [4, 5] (Jacobsen, Candan) and the log-parabola formula | the formulas | coarse spectrum from `fft-unpadded` |
| `hierarchical` | Coarse grid, then a fine search in a narrow band: a general technique, applied to the CAF in [6] (there inside quasi-coherent accumulation over narrowband channels); not claimed as a contribution | the two-stage logic | the two stages are other methods |
| `capon-burg` | Classical: Capon spectrum [2] with a Burg AR model [8, 9] | Burg model, Capon spectrum | `scipy.linalg` |
| `capon-sample` | Classical: Capon spectrum [2] from the sample autocorrelation matrix | Capon spectrum | `scipy.linalg` |
| `music` | Classical: MUSIC [3] | noise-subspace selection, MUSIC spectrum | `scipy.linalg` |

Notes:

- `filterbank-overlap-save` and `filterbank-scipy` run the same algorithm and differ only in the convolution. In the first, the sections of `rx` are transformed once and reused for every filter. The sources checked for the filter bank were [14] (Sec. 3.2 and its code: one full-length correlation per frequency), [1] and [6]; Stein [10] and the original of [15] were not checked.
- `fft-zeropad` is the naive baseline of the speed comparison: with `nfft = fs/df` it computes one FFT of that length per lag.
- `fft-unpadded` and `block-decim` use the same block sum: the first for one lag without zero padding, the second for all lags at once with the FFT padded to the grid.
- `parabolic-interp` is biased on an unpadded spectrum (up to 0.23 bin for a noise-free tone, `N = 500`); on a fine grid the bias is negligible. This is a property of the method.
- `three-bin-interp`: the formulas were checked against Candan [5] and by independent derivation, not against the original paper of Jacobsen and Kootsookos [4].

### References

1. A. A. Loginov, D. S. Marychev, O. A. Morozov, V. R. Fidelman, "Algorithm of Computing the Ambiguity Function in the Task of Simultaneous Estimation of Time-Frequency Parameters of Signals" (in Russian), *Izv. vuzov. Povolzhsky region. Tech. sci.*, 2013, No. 3 (27), pp. 62-74.
2. J. Capon, "High-resolution frequency-wavenumber spectrum analysis", *Proc. IEEE* 57(8), 1969, pp. 1408-1418.
3. R. O. Schmidt, "Multiple emitter location and signal parameter estimation", *IEEE Trans. Antennas Propag.* 34(3), 1986, pp. 276-280.
4. E. Jacobsen, P. Kootsookos, "Fast, accurate frequency estimators", *IEEE Signal Process. Mag.* 24(3), 2007, pp. 123-125.
5. C. Candan, "A method for fine resolution frequency estimation from three DFT samples", *IEEE Signal Process. Lett.* 18(6), 2011, pp. 351-354.
6. I. V. Grin', R. A. Ershov, O. A. Morozov, "Modified algorithm for calculating the ambiguity function in the problem of estimating the mutual time delays of wideband signals", *Radiophys. Quantum Electron.* 62(10), 2020, pp. 694-699. Russian original: *Izv. vuzov. Radiofizika* 62(10), 2019, pp. 779-786.
7. L. R. Rabiner, R. W. Schafer, C. M. Rader, "The chirp z-transform algorithm and its application", *Bell Syst. Tech. J.* 48(5), 1969, pp. 1249-1292.
8. J. P. Burg, "Maximum entropy spectral analysis", 37th Annual International Meeting of the Society of Exploration Geophysicists, Oklahoma City, 1967.
9. B. R. Musicus, "Fast MLM power spectrum estimation from uniformly spaced correlations", *IEEE Trans. Acoust., Speech, Signal Process.* ASSP-33(5), 1985, pp. 1333-1335.
10. S. Stein, "Algorithms for ambiguity function processing", *IEEE Trans. Acoust., Speech, Signal Process.* ASSP-29(3), 1981, pp. 588-599.
11. D. C. Rife, R. R. Boorstyn, "Single tone parameter estimation from discrete-time observations", *IEEE Trans. Inf. Theory* 20(5), 1974, pp. 591-598.
12. S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. I: Estimation Theory*, Prentice Hall, 1993.
13. T. Cokelaer, J. Hasch, "'Spectrum': Spectral analysis in Python", *J. Open Source Softw.* 2(18), 348, 2017.
14. C. L. Yatrakis, "Computing the Cross Ambiguity Function: A Review", M.S. thesis, Binghamton University, 2005.
15. R. Tolimieri, S. Winograd, "Computing the ambiguity surface", *IEEE Trans. Acoust., Speech, Signal Process.* ASSP-33(5), 1985, pp. 1239-1245.
16. L. R. Rabiner, B. Gold, *Theory and Application of Digital Signal Processing*, Prentice-Hall, Englewood Cliffs, NJ, 1975.

The originals of [4], [11] and [12] were not consulted; the formulas that depend on them (the Jacobsen formula, the tone bound) were verified by independent derivation and numerical tests.

### Related software

Open-source programs that compute a CAF or a similar delay-Doppler surface were surveyed on GitHub in October 2026; the survey is not exhaustive. We did not find a program that compares several CAF-based frequency-shift estimators on accuracy and speed, or combines them with interpolation, Capon or MUSIC refinement of the peak.

- [GNSS-SDR](https://github.com/gnss-sdr/gnss-sdr): acquisition stage, a CAF over Doppler and code phase.
- [pyapril](https://github.com/pyapril/pyapril): passive-radar detectors in Python.
- [caf_cookoff](https://github.com/Teque5/caf_cookoff): speed comparison of a filter-bank CAF in Python, Rust and Go.
- [blah2](https://github.com/30hours/blah2): passive-radar delay-Doppler map in C++; non-overlapping blocks, a correlation by FFT in each block, then an FFT across blocks.
- [passiveRadar](https://github.com/Max-Manning/passiveRadar): passive-radar range-Doppler in Python; a filter bank (one full-length correlation per frequency) and a block-decimation variant.
- [Spectrum](https://github.com/cokelaer/spectrum): Capon and MUSIC spectra [13]; used here for cross-checking.

## Test data

`cafest.core.signals.generate(SignalSpec(...), seed)` returns a pair `ref`, `rx`:

1. **Reference.** A complex baseband signal with a carrier (default `fs` = 600 kHz, carrier 30 kHz, 9600 bit/s, 10000 samples) and random data symbols. Modulations: `msk`, `psk2`, `psk4`, `qam16`.
2. **Received signal.** The reference, optionally delayed (the delay may be fractional) and multiplied by `exp(j*2*pi*shift*n/fs)`.
3. **Noise.** Complex Gaussian noise at the requested SNR in dB. With `noisy="rx"` only `rx` is noisy; with `noisy="both"` the reference too.
4. **Reproducibility.** Symbols and noise streams come from independent generators spawned from one `numpy.random.SeedSequence`, so the same seed gives the same signals.

## Platform and install

Developed on Apple Silicon (macOS, arm64); built and tested in CI on Linux and Windows (x86-64). CPU only, Python 3.12. GPU is not supported yet. Dependencies: NumPy, SciPy, PyYAML; the C++ extension (filter-bank kernel) is built with CMake and pybind11 (C++17).

```
uv sync                # environment from uv.lock
uv pip install .       # builds the C++ extension
pytest                 # about 15 s; the tests marked slow are the Monte-Carlo ones
```

## Layout

| path | content |
|---|---|
| `src/cafest/core/` | API, grid, signal generator, Cramér–Rao bounds, config loader, FFT/CZT/linear-algebra backend |
| `src/cafest/methods/` | the estimation methods, one module each |
| `src/cpp/` | C++ kernel for the filter bank |
| `configs/default.yaml` | default experiment |
| `reference/` | slow reference implementations written straight from the definitions |
| `tests/`, `tools/` | tests; scripts for checks, experiments and benchmarks |

## What is checked

- All CAF methods (`fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` with `d=1`) give the same CAF as the direct sum from the definition.
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound [11, 12] by Monte-Carlo.
- Capon and MUSIC agree with the independent `Spectrum` library [13] (optional extra `validation`) to numerical precision for the same covariance matrix.
- The public interface is fixed by a snapshot test (`tests/contract_v1.json`).

## Known limitations

- `capon-burg` divides by the prediction-error power, so a noise-free pure tone gives a divide-by-zero warning; finite SNR is assumed.
- `capon-sample` and `music` with the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`).
- `fft-zeropad` needs `fs/df` to be an integer; `block-decim` needs `fs/(d*df)` to be an integer, `df` not coarser than the decimated resolution, and a band inside `+-fs/(2d)` (see [API.md](API.md)).
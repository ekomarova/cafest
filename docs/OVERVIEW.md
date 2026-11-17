# cafest: overview

`cafest` estimates the frequency shift (Doppler) between a reference signal and a received signal from their cross-ambiguity function (CAF). It has twelve methods behind one call, a test signal generator, Cramér–Rao bounds and a YAML experiment configuration. The call interface is in [API.md](API.md).

## How it works

Given a reference `ref` and a received signal `rx`, `cafest` evaluates the CAF and takes its maximum. The grid methods compute the CAF at every grid frequency, so their accuracy is limited by the grid step; the refiners find a coarse peak first and then locate it between grid nodes. The delay is either known (mode A) or searched over a window of lags (mode B).

```mermaid
flowchart LR
    IN["ref, rx, frequency grid"] --> D{"delay"}
    D -->|"known (mode A)"| CAF["CAF over frequencies"]
    D -->|"unknown (mode B)"| WIN["CAF over a window of lags"]
    WIN --> CAF
    CAF --> G["peak on the grid:<br/>czt, fft-zeropad, filterbank-*, block-decim"]
    CAF --> R["peak between nodes:<br/>parabolic-interp, three-bin-interp,<br/>hierarchical, capon-*, music"]
```

In mode B the refiners first find the lag with a coarse `fft-unpadded` search, then refine the frequency at that lag.

## Methods and their sources

The heavy numerical steps (FFT, CZT, convolution, SVD, matrix products) call SciPy or NumPy, always through `core/backend.py`. The peak search is shared (`core/peak.py`).

| method | origin | implemented here |
|---|---|---|
| `fft-unpadded` | Classical: spectrum of `rx * conj(ref)` | optional sum over blocks of `k` samples |
| `fft-zeropad` | Standard: FFT with zero padding to the grid step | |
| `czt` | Standard: chirp z-transform in a band [7] | |
| `filterbank-overlap-save` | The filter-bank form of the CAF [14, 15], evaluated by overlap-save convolution [16]; the spectra of the sections of `rx` are computed once and shared by all filters | the filter bank, splitting into sections, combining the results |
| `filterbank-scipy` | The same filter bank with a ready-made convolution (`scipy.signal.oaconvolve`) | the filter bank |
| `block-decim` | Published [1], after Stein [10] | block sums for all lags, rearrangement of the matrix diagonals |
| `parabolic-interp` | Classical: parabola through three points | the parabola |
| `three-bin-interp` | Published [4, 5] (Jacobsen, Candan) and the log-parabola formula | the formulas |
| `hierarchical` | Coarse grid, then a fine search in a narrow band: a general technique, applied to the CAF in [6] | the two-stage logic |
| `capon-burg` | Classical: Capon spectrum [2] with a Burg AR model [8, 9] | Burg model, Capon spectrum |
| `capon-sample` | Classical: Capon spectrum [2] from the sample autocorrelation matrix | Capon spectrum |
| `music` | Classical: MUSIC [3] | noise-subspace selection, MUSIC spectrum |

- `filterbank-overlap-save` and `filterbank-scipy` run the same algorithm and differ only in the convolution.
- The formulas of `three-bin-interp` were checked against Candan [5] and by independent derivation.

## Test data

`generate(SignalSpec(...), seed)` in `cafest.core.signals` returns a pair `ref`, `rx`. The reference is a complex baseband signal with a carrier (default `fs` = 600 kHz, carrier 30 kHz, 9600 bit/s, 10000 samples; `msk`, `psk2`, `psk4` or `qam16`) with random symbols. `rx` is the reference, optionally delayed (the delay may be fractional) and multiplied by `exp(j*2*pi*shift*n/fs)`, plus complex Gaussian noise at the requested SNR (`noisy="rx"`: only `rx` is noisy, `"both"`: the reference too). Symbols and noise come from independent streams of one `numpy.random.SeedSequence`, so a seed reproduces a pair.

## What is checked

- All CAF methods (`fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` with `d=1`) give the same CAF as the direct sum from the definition.
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound [11, 12] by Monte-Carlo.
- Capon and MUSIC agree with the independent `Spectrum` library [13] (optional extra `validation`) to numerical precision for the same covariance matrix.
- The public interface is fixed by a snapshot test (`tests/contract_v1.json`).

## Known limitations

Found in the sanity tests (`tests/sanity/`); they matter when choosing parameters and are not defects.

- **Lag bias in mode B.** The CAF is a plain sum over the overlap, so for short, strongly oversampled signals (MSK, 62.5 samples per bit, N = 2000) the maximum can fall one sample towards lag 0 (a delay of 7 gave 6). PSK2 does not show it, and it disappears when `s2` is long enough that all of `s1` overlaps at every lag.
- **Refiners pick the lag with the unpadded coarse stage.** For MSK with a shift between FFT bins that lag curve is flat and scalloping can move its maximum by up to 2 samples; the grid methods find the lag from the fine grid.
- **`parabolic-interp`** on an unpadded spectrum is biased by up to 0.234 bin without noise; on a fine grid the bias is negligible.
- **`three-bin-interp`:** `jacobsen` and `candan` assume a tone that fills the whole frame (error below 5e-6 bin, but about 0.006 bin at 96% coverage and 0.14 bin at 75%); `logparabola` is exact only for a Gaussian peak (bias up to 0.166 bin on a rectangular-window spectrum).
- **`capon-burg`** gives a divide-by-zero warning for a noise-free pure tone; finite SNR is assumed.
- **`capon-sample` and `music`** at the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`) and use the autocorrelation of one record: two tones half a resolution cell apart (0.5 fs/N) are not resolved at N = 256, 30 dB.

## References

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

The originals of [4], [10], [11], [12] and [15] were not consulted; the formulas that depend on them (the Jacobsen formula, the tone bound) were verified by independent derivation and numerical tests.

## Related software

Open-source programs that compute a CAF or a similar delay-Doppler surface, found on GitHub in October 2026 (the list is not exhaustive):

- [GNSS-SDR](https://github.com/gnss-sdr/gnss-sdr): acquisition stage, a CAF over Doppler and code phase.
- [pyapril](https://github.com/pyapril/pyapril): passive-radar detectors in Python.
- [caf_cookoff](https://github.com/Teque5/caf_cookoff): speed comparison of a filter-bank CAF in Python, Rust and Go.
- [blah2](https://github.com/30hours/blah2): passive-radar delay-Doppler map in C++; non-overlapping blocks, a correlation by FFT in each block, then an FFT across blocks.
- [passiveRadar](https://github.com/Max-Manning/passiveRadar): passive-radar range-Doppler in Python; a filter bank (one full-length correlation per frequency) and a block-decimation variant.
- [Spectrum](https://github.com/cokelaer/spectrum): Capon and MUSIC spectra [13]; used here for cross-checking.

# cafest: overview

`cafest` estimates the frequency shift (Doppler) between a reference signal and a received signal from their cross-ambiguity function (CAF). It has thirteen methods behind one call, a test signal generator and Cramér–Rao bounds. The call interface is in [API.md](API.md).

## How it works

Given a reference `ref` and a received signal `rx`, `cafest` evaluates the CAF and takes its maximum. The grid methods compute the CAF at every frequency of the requested grid, so their accuracy is limited by the step `df`. `fft-unpadded` takes the FFT of the product without zero padding: its bins are `fs/N` wide, so it gives only a coarse peak, and it is the starting point of the refiners, which locate the peak between bins. The delay is either known or searched over a window of lags (`lags`). With `lags` the refiners first find the lag with a coarse `fft-unpadded` search, then refine the frequency at that lag; `parabolic-interp` can instead start from `fft-zeropad` or `czt`, `hierarchical` ends with a fine `czt` or filter-bank search in a narrow band, and `dtft-newton` finds the peak between the bins with Newton's method, with no fine grid.

## Methods and their sources

The heavy numerical steps (FFT, CZT, convolution, SVD, matrix products) call SciPy or NumPy directly. The peak search is shared (`core/peak.py`).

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
| `dtft-newton` | Classical: fine search of the periodogram maximum after a coarse FFT [11]; no novelty claimed | the Newton iteration on the derivative of `\|A(f)\|^2`, the start from the parabola through the three bins, the bounded-search fallback |
| `capon-burg` | Classical: Capon spectrum [2] with a Burg AR model [8, 9] | Burg model, Capon spectrum |
| `capon-sample` | Classical: Capon spectrum [2] from the sample autocorrelation matrix | Capon spectrum |
| `music` | Classical: MUSIC [3] | noise-subspace selection, MUSIC spectrum |

- `filterbank-overlap-save` and `filterbank-scipy` run the same algorithm and differ only in the convolution.
- The formulas of `three-bin-interp` were checked against Candan [5] and by independent derivation.

## Signal model

All methods assume one constant frequency shift of the same waveform, `rx[n] = ref[n - d] * exp(j*2*pi*f*n/fs)` plus noise, for complex envelopes. The bandwidth does not matter. Not modelled: scaling of the time axis (the wideband ambiguity function; the model holds while `(shift / carrier) * B * T << 1`), a drifting shift and several shifts in one pair.

A one-off check (not in the test suite; `N` = 10000, SNR 10 dB) of MSK at 62.5 samples per bit against MSK, PSK2, PSK4 and QAM16 at 3 to 6 samples per bit (1 to 2 Mbit/s at 6 MHz; set `fs` and `bitrate` in `SignalSpec`):

- The accuracy of the methods does not depend on the bandwidth: `czt`, `fft-zeropad`, `block-decim` and `hierarchical` stay within 1.3 times the Cramér–Rao bound.
- The coarse lag stage of the refiners found the true lag in 30 % of 20 runs on the narrow MSK and in 20 of 20 on the wide signals.
- `three-bin-interp` (`jacobsen`, `candan`) is 6.5 to 24 times the bound for QAM16 (1.1 to 1.6 for MSK, PSK2, PSK4), because the amplitude of `rx * conj(ref)` varies.
- At 6 MHz `fft-zeropad`, `block-decim`, `hierarchical`, `capon-*` and `music` are slower: the FFT is padded to `fs / df` points, and the fine band of the refiners grows with the coarse bin `fs / N` at a fixed step of 0.01 Hz. `step_hz` = 0.1 restores the cost without a noticeable loss of accuracy.

## Input data

`ref` and `rx` must be complex envelopes. A real array is accepted without a warning (converted to `complex128` with a zero imaginary part), but what comes out depends on what the array is:

| data | result |
|---|---|
| Complex envelope (MSK, PSK2, PSK4, QAM16), any carrier and bandwidth | Works. This is what the tests cover. |
| Real envelope without a carrier (baseband BPSK) | Works: it is a valid complex envelope. |
| Real passband signal (for example ADC samples at an intermediate frequency), both arrays real | The shift is not determined: the CAF has two equal peaks at +shift and -shift, so the sign is arbitrary. `capon-burg`, `capon-sample` and `music` are biased as well. Convert to an analytic signal or to complex baseband first. |
| One array real, the other complex | The sign is kept. `music` and, less, `capon-burg` and `capon-sample` are biased by a second term near twice the carrier; the other methods behave as on complex data. |
| Analytic signal made from a real one (`scipy.signal.hilbert`) | The other methods behave as on complex data; `capon-burg`, `capon-sample` and `music` stay biased even without noise. |
| Wideband Doppler, a drifting shift, several shifts | Outside the model. |
| Coloured noise, I/Q imbalance, a DC offset | Not checked. |


## Test data

`generate(SignalSpec(...), seed)` in `cafest.signals` returns a pair `ref`, `rx`. The reference is a complex baseband signal with a carrier (default `fs` = 600 kHz, carrier 30 kHz, 9600 bit/s, 10000 samples; `msk`, `psk2`, `psk4` or `qam16`) with random symbols. `rx` is the reference, optionally delayed (the delay may be fractional) and multiplied by `exp(j*2*pi*shift*n/fs)`, plus complex Gaussian noise at the requested SNR (`noisy="rx"`: only `rx` is noisy, `"both"`: the reference too). Symbols and noise come from independent streams of one `numpy.random.SeedSequence`, so a seed reproduces a pair.

## What is checked

- All CAF methods (`fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` with `d=1`) give the same CAF as the direct sum from the definition.
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound [11, 12] by Monte-Carlo.
- Capon and MUSIC agree with the independent `Spectrum` library [13] (a dev dependency of the tests) to numerical precision for the same covariance matrix.

## Known limitations

Found in the sanity tests (`tests/sanity/`); they matter when choosing parameters and are not defects.

- **Lag bias in the lag search.** The CAF is a plain sum over the overlap, so for short, strongly oversampled signals (MSK, 62.5 samples per bit, N = 2000) the maximum can fall one sample towards lag 0 (a delay of 7 gave 6). PSK2 does not show it, and it disappears when `rx` is long enough that all of `ref` overlaps at every lag.
- **Refiners pick the lag with the unpadded coarse stage.** For MSK with a shift between FFT bins that lag curve is flat and scalloping can move its maximum by up to 2 samples; the grid methods find the lag from the fine grid.
- **`parabolic-interp`** on an unpadded spectrum is biased by up to 0.234 bin without noise; on a fine grid the bias is negligible.
- **`dtft-newton`** searches one coarse bin on each side of the strongest in-band bin and is not clipped to the grid: when the true peak lies just beyond the band edge the result is outside the band, by at most one coarse bin (`fs/N`). If the strongest bin is a noise peak (SNR below the threshold of the coarse stage), it refines that peak, like every refiner. Newton's method needs a negative curvature at each step; otherwise, or after `max_iter` steps, a bounded search of the same interval takes over (`diagnostics["fallback"]` is then `True`). Compared with a dense search of the direct sum, the result differs by less than `sqrt(eps) * fs / N` (about 9e-6 Hz at `fs` = 600 kHz and `N` = 1000): that is the limit of any search that compares values of `|A|`, which is flat at its peak, not an error of the method.
- **`three-bin-interp`:** `jacobsen` and `candan` assume a tone that fills the whole frame (error below 5e-6 bin, but about 0.006 bin at 96% coverage and 0.14 bin at 75%); `logparabola` is exact only for a Gaussian peak (bias up to 0.166 bin on a rectangular-window spectrum). They also fail on QAM16 (see "Signal model").
- **`capon-burg` on a noise-free tone.** A tone is predicted exactly, so the Burg fit's prediction-error power is 0 or rounding noise and the Capon spectrum divides by it; the Spectrum library has the same limit (its `arburg` raises a `ValueError` for more than half of noise-free tones). `capon-burg` uses the plain Burg fit and agrees with Spectrum's `minvar` to rounding wherever Spectrum returns a result (tests: `tests/test_capon_burg_noiseless.py`). Only if the plain fit breaks down is it repeated with a small ridge (`BURG_FALLBACK_RIDGE` = 1e-8, found by trying values, not derived), so the peak stays at the tone instead of NaN. At very high SNR (above about 90 dB) the spectrum values of the plain fit are limited by rounding, as in Spectrum; the peak position stays right.
- **`capon-sample` and `music`** at the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`) and use the autocorrelation of one record: two tones half a resolution cell apart (0.5 fs/N) are not resolved at N = 256, 30 dB. The default 0.05 is the largest order fraction tried on a development data set (N = 10000, SNR 0 to 20 dB), where the error was still falling; it is not a proven optimum. To choose the order or another parameter for your signals, see `tools/experiments/README.md`.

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

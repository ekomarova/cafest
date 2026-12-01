# Changelog

All notable changes to the project will be documented in this file.

## [0.1.0] - 2026-MM-DD
### Added
- Added `cafest.estimate(method, ref, rx, grid, ...)`: one call for 13 estimators of the frequency shift, with a known delay or a search over a window of lags (`lags=(lo, hi)`)
- Added the CAF methods on a frequency grid: `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim`, and the coarse spectrum `fft-unpadded`
- Added the peak refinement methods: `parabolic-interp`, `three-bin-interp`, `hierarchical`, `dtft-newton`, `capon-burg`, `capon-sample`, `music`
- Added the test signal generator `cafest.signals` (MSK, PSK and QAM with noise, fixed seeds)
- Added Cramér–Rao bounds for the frequency of a tone (`cafest.crlb`)
- Added slow reference implementations in `reference/` and checks of the CAF against `scipy` and a hand-worked example [#6](https://github.com/ekomarova/cafest/pull/6); `capon-burg` is also checked against the `Spectrum` library [#11](https://github.com/ekomarova/cafest/pull/11)
- Added the stage-timing benchmark that profiles all methods on your own signals [#12](https://github.com/ekomarova/cafest/pull/12) and the parameter sweep for experiments [#15](https://github.com/ekomarova/cafest/pull/15)

### Fixed
- Kept `capon-burg` defined on noise-free tones [#11](https://github.com/ekomarova/cafest/pull/11)
- Gave `parabolic-interp` and `three-bin-interp` the clear `ValueError` for a band narrower than one bin of the unpadded spectrum [#13](https://github.com/ekomarova/cafest/pull/13)
- Fixed `filterbank-overlap-save` failing with `could not broadcast` when `rx` is much longer than the lag window [#17](https://github.com/ekomarova/cafest/pull/17)
- Made `capon-burg`, `capon-sample` and `music` raise `ValueError` for an order larger than the signal and for a fine grid too large for memory (`MAX_FINE_BYTES`) [#18](https://github.com/ekomarova/cafest/pull/18)
- Made `GridSpec` reject NaN, infinity, `fs <= 0`, `df <= 0` and `f_min > f_max` on construction [#19](https://github.com/ekomarova/cafest/pull/19)
- Made `estimate` reject NaN, infinity and all-zero `ref` or `rx` with a `ValueError` [#20](https://github.com/ekomarova/cafest/pull/20)

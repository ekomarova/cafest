# Sanity tests

Quick acceptance tests for the public API `cafest.estimate`. They use simple cases with known answers (a tone with a known shift, a signal with a known delay, closed-form theory) and check that every method returns an approximately correct delay and frequency shift. They do not replace the unit tests in `tests/`; they answer the question "does each method give a sensible result before we compare methods on accuracy and speed".

```
uv run pytest -m "sanity and not slow"   # about 50 s
uv run pytest -m sanity                  # about 3 min
```

All tests here carry the `sanity` marker automatically (`conftest.py`); slow ones also carry `slow`.

## Rules

- Only the public API (`cafest.estimate`, `GridSpec`), `cafest.core.signals` and, for the bound, `cafest.core.crlb` are used. The one exception is `reference/direct.py`, the slow direct definition of the CAF, used as an independent check of `block-decim`.
- Everything is deterministic: seeds are fixed lists of integers (`sanity_common.seed`), so a rerun gives identical numbers.
- Sign convention: `A(tau, f) = sum_k s2[k + tau] conj(s1[k]) exp(-j 2 pi f k / fs)`. A positive frequency shift of `s2` gives a positive `f_hat`; a delay of `s2` gives a positive `tau_hat`.
- Expected values come from theory, from properties (invariances, symmetries) or from an independent NumPy computation inside the test. They are never copied from the output of the code under test. Every tolerance has a comment next to it saying where the number comes from. A tolerance is not widened to make a test pass; if a test fails, the cause is a package defect, a test defect or a wrong expectation, and the last two are corrected with evidence.

## What is checked

| file | content |
|---|---|
| `test_delay.py` | integer and fractional delays without noise (mode B), for all methods |
| `test_frequency.py` | shift on grid nodes; shift between nodes (bias curves of the interpolators against closed forms); delay and shift together |
| `test_invariances.py` | common phase, amplitude scale, swapping the signals, conjugation, shifts by whole bins and grid steps |
| `test_edge_cases.py` | zero and band-edge shifts, negative shifts, edges of the lag window, short and odd lengths, input dtype and layout, `block-decim` lengths |
| `test_noise.py` | Monte-Carlo with noise (slow): bias, agreement of equivalent methods, comparison with the tone bound, trends with SNR and length, quantisation floor, SNR threshold |
| `test_theory.py` | rectangular-window lobe and sidelobe, pseudo-spectrum peak and resolution of two tones, tone bound against a numeric Fisher matrix, grid methods against the direct definition of the CAF on all lags, `block-decim` attenuation law and admissible decimation, `hierarchical` search |
| `test_snapshots.py` | stored estimates of every method on three fixed scenarios (see below) |

## Method groups

`sanity_common.py` lists 17 method variants in groups, and the tests loop over them:

- grid methods: `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` (d = 1 and 8): resolution is the grid step;
- unpadded-spectrum methods: `fft-unpadded`, `parabolic-interp`, `three-bin-interp` (jacobsen, candan, logparabola): resolution is one bin `fs/N`;
- `parabolic-interp` on a zero-padded or CZT grid;
- `hierarchical`;
- pseudo-spectrum methods: `capon-burg`, `capon-sample`, `music`. "Noiseless" means 100 dB here (the Burg form divides by the prediction-error power); the matrix order is 16.

## Delay tests and the lag window

For delay tests `s2` is made longer than `s1` by `ext` samples on both sides (`sanity_common.pair`, lag window `(0, 2 * ext)`, true lag `delay + ext`). With equal-length signals the plain CAF sum favours small lags because a lag with a longer overlap adds more terms; for strongly oversampled MSK that shifts the maximum by a sample. See "Known limitations" in `docs/OVERVIEW.md`.

## Measured numbers and snapshots

- Tests call `record(...)` for numbers worth keeping (bias curves, RMSE ratios, thresholds). They are written to `results/last_run.json` at the end of a session. The folder is not tracked.
- `snapshots/estimates.json` holds the estimates of all method variants on three fixed scenarios; `test_snapshots.py` compares new results with it (`rtol = atol = 1e-9`) to catch accidental changes after later edits. The file is not tracked, and the test is skipped when it is missing. Create it with `uv run python tests/sanity/make_snapshots.py` after the results have been checked, and recreate it only when a change of the numbers is intended. The values depend on the platform and library versions.

## Adding a test

Pick the method group, build the signals with `pair(...)`, call `run(m, s1, s2, grid, ...)`, and state the tolerance with its origin in a comment. Use `tol_hz` for a tone exactly on a node. Add new method variants to `sanity_common.py`, not to individual tests.

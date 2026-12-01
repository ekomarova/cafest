# CAFest

Test bench and reference implementations of 13 estimators of the frequency shift (Doppler) between a reference and a received signal, computed from their cross-ambiguity function (CAF). One call, the same data, accuracy against the Cramér–Rao bound, and speed.

## Installing

```
pip install cafest
```

Python 3.11 or newer.

## Example

```python
import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

pair = generate(SignalSpec(shift=2345.6, snr_db=10.0), seed=1)   # test signals: pair.ref, pair.rx
grid = GridSpec(fs=600e3, f_min=0.0, f_max=10e3, df=1.0)          # frequencies to search, Hz

print(cafest.estimate("czt", pair.ref, pair.rx, grid).f_hat)           # 2346.0 (nearest node of the 1 Hz grid)
print(cafest.estimate("hierarchical", pair.ref, pair.rx, grid).f_hat)  # 2345.54 (refined)
```

![CAF near the peak, the 1 Hz grid nodes and the refined estimate](docs/img/estimate_example.png)

The true shift is 2345.6 Hz. All methods share the call `cafest.estimate(...)`, so they can be run on the same data and compared. The figure is made by `tools/docs/plot_readme_figure.py`.

### Your own signals

`ref` and `rx` can be any 1-D complex arrays, not only those made by `cafest.signals`. The sampling rate is given in the grid: `GridSpec(fs=...)` must be the real sampling rate of your signals, otherwise the result is in wrong Hz.

```python
grid = GridSpec(fs=250e3, f_min=0.0, f_max=3000.0, df=1.0)   # signals sampled at 250 kHz, search 0..3000 Hz
print(cafest.estimate("fft-zeropad", ref, rx, grid).f_hat)    # ref, rx: your arrays of equal length
```

## Who it is for

- Researchers and students in passive radar, GNSS and sonar who need to choose or compare CAF-based frequency-shift estimators.
- Authors of a new method: put it behind the same call and compare it with the others.

## What it does and does not do

It covers the estimation stage: given a reference and a received signal (and, for an unknown delay, a window of lags) it returns the frequency shift in Hz. Pre-processing (clutter and direct-signal suppression), detection (CFAR), tracking and several targets are outside the package. CPU only.

The model is one constant frequency shift (narrowband Doppler); scaling of the time axis (the wideband ambiguity function), a drifting shift and several shifts in one pair are not modelled, see [docs/OVERVIEW.md](docs/OVERVIEW.md).

The input is one pair of 1-D signals. Several channels, batches of pairs or 2-D signals are not supported (`estimate` raises `ValueError` for an array that is not 1-D); to process many pairs, call `estimate` in a loop.

## Methods

13 methods in three groups:

| group | methods |
|---|---|
| CAF on a frequency grid | `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` |
| coarse spectrum (bins `fs/N` wide, no zero padding) | `fft-unpadded` |
| refinement of the peak | `parabolic-interp`, `three-bin-interp`, `hierarchical`, `dtft-newton`, `capon-burg`, `capon-sample`, `music` |

Two ways to call it: with a known delay (the signals are aligned), or with `lags=(lo, hi)` to search a window of lags for the delay.

### Which method to choose

Starting points; the biases and failure cases are in "Known limitations" of [docs/OVERVIEW.md](docs/OVERVIEW.md).

| if you need | start with |
|---|---|
| the CAF on a grid of any step and band | `czt` (no grid restrictions); `fft-zeropad` when `fs/df` is an integer |
| an estimate finer than the grid step | `hierarchical` (coarse grid, then a fine search around the peak); `dtft-newton` (no grid: Newton's method on the peak of the FFT) |
| a cheap refinement of an FFT peak | `parabolic-interp` on a fine grid; `three-bin-interp` for a tone that fills the whole frame |
| an unknown delay (`lags=(lo, hi)`) | any grid method over a window of lags; the refiners first find the lag with a coarse `fft-unpadded` stage |
| all lags at once | `block-decim` (block sums; `d = 1` is exact, a larger `d` is approximate and suits small shifts) |
| high-resolution spectral estimates | `capon-sample`, `music`: expensive, mostly for comparison |

## Status and limitations

Early version (0.1.0, alpha).

- `capon-burg` is a poor estimator for this task; `capon-sample` and `music` are slow (a few seconds per call at N = 10000).
- Results come from simulation on synthetic signals with white noise; do not transfer conclusions about which method is better to real data without checking. See "Known limitations" in [docs/OVERVIEW.md](docs/OVERVIEW.md).

## Building

The package is pure Python. Build it from the repository root with [uv](https://docs.astral.sh/uv/); the build backend is hatchling and uv fetches it itself:

```
uv build --wheel
```

The wheel appears in `dist/`. Install it with `pip install dist/*.whl`.

To run the tests against the built wheel (this is what CI does):

```
uv sync --no-install-project --group dev
uv pip install dist/*.whl
uv run --no-sync pytest
```

## More information

- [docs/OVERVIEW.md](docs/OVERVIEW.md): how the package works, where each method comes from, how test data is generated, known limitations, references, related software.
- [docs/API.md](docs/API.md): full description of `estimate`, `Result` and the method parameters.
- [tests/sanity/](tests/sanity/): quick acceptance tests with known answers (`pytest -m sanity`); each test file starts with a docstring that says what it checks.

## References and credits

The methods are implementations of published algorithms; the sources are listed in [docs/OVERVIEW.md](docs/OVERVIEW.md).

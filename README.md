# CAFest

Test bench and reference implementations of 12 estimators of the frequency shift (Doppler) between a reference and a received signal, computed from their cross-ambiguity function (CAF). One call, the same data, accuracy against the Cramér–Rao bound, and speed.

`pip install cafest` · Python 3.12 or newer · pure Python, one wheel for any platform.

## Example

```python
import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

pair = generate(SignalSpec(shift=2345.6, snr_db=10.0), seed=1)   # test signals: pair.ref, pair.rx
grid = GridSpec(fs=600e3, f_min=0.0, f_max=10e3, df=1.0)          # frequencies to search, Hz

print(cafest.estimate("czt", pair.ref, pair.rx, grid).f_hat)           # 2346.0 (nearest node of the 1 Hz grid)
print(cafest.estimate("hierarchical", pair.ref, pair.rx, grid).f_hat)  # 2345.54 (refined)
```

![CAF near the peak, the 1 Hz grid nodes and the refined estimate](docs/img/estimate_example.png)

The true shift is 2345.6 Hz. All methods share the call `cafest.estimate(...)`, so they can be run on the same data and compared. The figure is made by `tools/docs/plot_readme_figure.py`.

## Who it is for

- Researchers and students in passive radar, GNSS and sonar who need to choose or compare CAF-based frequency-shift estimators.
- Authors of a new method: put it behind the same call and compare it with the others.
- Teaching: the slow reference implementations are written straight from the definitions.

## What it does and does not do

It covers the estimation stage: given a reference and a received signal (and, for an unknown delay, a window of lags) it returns the frequency shift in Hz. Pre-processing (clutter and direct-signal suppression), detection (CFAR), tracking and several targets are outside the package. CPU only.

## Methods

12 methods in three groups:

| group | methods |
|---|---|
| CAF on a frequency grid | `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` |
| coarse spectrum (bins `fs/N` wide, no zero padding) | `fft-unpadded` |
| refinement of the peak | `parabolic-interp`, `three-bin-interp`, `hierarchical`, `capon-burg`, `capon-sample`, `music` |

Two modes: known delay (mode A) and unknown delay with a search over a window of lags (mode B).

### Which method to choose

Starting points; the biases and failure cases are in "Known limitations" of [docs/OVERVIEW.md](docs/OVERVIEW.md).

| if you need | start with |
|---|---|
| the CAF on a grid of any step and band | `czt` (no grid restrictions); `fft-zeropad` when `fs/df` is an integer |
| an estimate finer than the grid step | `hierarchical` (coarse grid, then a fine search around the peak) |
| a cheap refinement of an FFT peak | `parabolic-interp` on a fine grid; `three-bin-interp` for a tone that fills the whole frame |
| an unknown delay (mode B) | any grid method over a window of lags; the refiners first find the lag with a coarse `fft-unpadded` stage |
| all lags at once | `block-decim` (block sums; `d = 1` is exact, a larger `d` is approximate and suits small shifts) |
| high-resolution spectral estimates | `capon-sample`, `music`: expensive, mostly for comparison |

## What else is included

- A test signal generator (MSK, BPSK, QPSK, 16-QAM) with noise at a given SNR and reproducible seeds.
- Cramér–Rao bounds for the frequency of a tone, with a numeric Fisher matrix.
- YAML-driven experiment configuration.
- Slow reference implementations written straight from the definitions, used by the tests.

## Status and limitations

Early version (0.1.0, alpha). The comparison of the methods in accuracy and speed is not published yet.

- `capon-burg` is a poor estimator for this task; `capon-sample` and `music` are slow (a few seconds per call at N = 10000).
- Results come from simulation on synthetic signals with white noise; do not transfer conclusions about which method is better to real data without checking. See "Known limitations" in [docs/OVERVIEW.md](docs/OVERVIEW.md).

## Development

```
uv sync --extra validation
uv run pytest
```

## More information

- [docs/OVERVIEW.md](docs/OVERVIEW.md): how the package works, where each method comes from, how test data is generated, known limitations, references, related software.
- [docs/API.md](docs/API.md): full description of `estimate`, `Result` and the method parameters.
- [tests/sanity/README.md](tests/sanity/README.md): quick acceptance tests with known answers (`pytest -m sanity`), what they check and how to read them.

## References and credits

The methods are implementations of published algorithms; the sources are listed in [docs/OVERVIEW.md](docs/OVERVIEW.md). This package is independent and is not affiliated with the authors of the cited works.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
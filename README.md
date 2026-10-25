# CAFest

A research library for comparing methods that estimate the frequency shift (Doppler) between a reference and a received signal from their cross-ambiguity function (CAF).

The package is called `cafest` (`import cafest`). All methods share one call, `cafest.estimate(...)`, so they can be run on the same data and compared on accuracy and speed.

## Methods

12 methods in two groups:

| group | methods |
|---|---|
| CAF on a frequency grid | `fft-unpadded`, `fft-zeropad`, `czt`, `filterbank-overlap-save`, `filterbank-scipy`, `block-decim` |
| refinement of the peak | `parabolic-interp`, `three-bin-interp`, `hierarchical`, `capon-burg`, `capon-sample`, `music` |

Two modes: known delay (mode A) and unknown delay with a search over a window of lags (mode B).

## What else is included

- A test signal generator (MSK, BPSK, QPSK, 16-QAM) with noise at a given SNR and reproducible seeds.
- Cramér–Rao bounds for the frequency of a tone, with a numeric Fisher matrix.
- YAML-driven experiment configuration.
- Slow reference implementations written straight from the definitions, used by the tests.

## Status

Early version (0.1.0). CPU only, Python 3.12. Developed on Apple Silicon (macOS); built and tested in CI on Linux and Windows (x86-64). The comparison of the methods in accuracy and speed is not published yet.

## Limitations

- Tested only on Apple Silicon (macOS, CPU), Python 3.12; Windows, Linux and GPU are not supported yet.
- `capon-burg` is a poor estimator for this task; `capon-sample` and `music` are slow (a few seconds per call at N = 10000).
- Results come from simulation on synthetic signals with white noise. See "Known limitations" in [docs/OVERVIEW.md](docs/OVERVIEW.md) and "Known behaviours" in [docs/API.md](docs/API.md).

## Install

```
uv sync
uv pip install .
pytest
```

## Example

```python
import cafest
from cafest import GridSpec
from cafest.core.signals import SignalSpec, generate

pair = generate(SignalSpec(shift=2345.6, snr_db=10.0), seed=1)   # test signals: pair.ref, pair.rx
grid = GridSpec(fs=600e3, f_min=0.0, f_max=10e3, df=1.0)          # frequencies to search, Hz

print(cafest.estimate("czt", pair.ref, pair.rx, grid).f_hat)           # 2346.0 (grid step 1 Hz)
print(cafest.estimate("hierarchical", pair.ref, pair.rx, grid).f_hat)  # 2345.54 (refined)
```

## More information

- [docs/OVERVIEW.md](docs/OVERVIEW.md): how the package works, which methods are implemented here and which use SciPy, how test data is generated, related software, references.
- [docs/API.md](docs/API.md): full description of `estimate`, `Result` and the method parameters.
- [tests/sanity/README.md](tests/sanity/README.md): quick acceptance tests with known answers (`pytest -m sanity`), what they check and how to read them.

## References and credits

The methods are implementations of published algorithms; the sources are listed in [docs/OVERVIEW.md](docs/OVERVIEW.md). This package is independent and is not affiliated with the authors of the cited works.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
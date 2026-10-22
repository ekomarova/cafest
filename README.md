# cafest

Estimation of the frequency shift (Doppler) between a reference and a received signal from their cross-ambiguity function (CAF).

## What is included

- 12 estimation methods: FFT, chirp z-transform, filter bank (overlap-save and SciPy convolution), block decimation, parabolic and three-bin interpolation, Capon, MUSIC and a hierarchical coarse-to-fine search.
- Two modes: known delay (mode A) and unknown delay with a search over a window of lags (mode B).
- A test signal generator (MSK, BPSK, QPSK, 16-QAM, with noise at a given SNR).
- Cramér–Rao bounds for the frequency of a tone.
- YAML-driven experiment configuration.

Apple Silicon (macOS), CPU only, Python 3.12.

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

- [docs/OVERVIEW.md](docs/OVERVIEW.md): how the package works, which methods are implemented here and which use SciPy, how test data is generated, references.
- [docs/API.md](docs/API.md): full description of `estimate`, `Result` and the method parameters.

## License

BSD 3-Clause, see [LICENSE](LICENSE).

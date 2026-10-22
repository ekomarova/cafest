# cafest: overview

`cafest` is a Python package with a C++ extension for estimating the frequency shift (Doppler) between two signals from their cross-ambiguity function (CAF). It contains twelve estimation methods (FFT, chirp z-transform, filter bank, block decimation, interpolation, Capon, MUSIC and a hierarchical search), a signal generator, Cramér–Rao bounds and a YAML-driven experiment configuration. The call interface is described in [API.md](API.md).

## Platform

Tested on Apple Silicon (macOS, arm64), CPU only, Python 3.12. Windows, Linux and GPU are not supported yet.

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
- Noiseless signals are recovered to numerical precision; noisy signals are compared with the Cramér–Rao bound by Monte-Carlo.
- Capon and MUSIC are checked against the independent `Spectrum` library (optional extra `validation`).
- The public interface is fixed by a snapshot test (`tests/contract_v1.json`).

## Known limitations

- `capon-burg` divides by the prediction-error power, so a noise-free pure tone gives a divide-by-zero warning; finite SNR is assumed.
- `capon-sample` and `music` with the order `p = 0.05 N` cost about `p^2 * F` operations (a few seconds per call at `N = 10000`, `F = 12001`).
- `fft-zeropad` and `block-decim` need `fs/df` to be an integer.

# CLAUDE.md

## Project

`cafest` is a research library (Python 3.12 + a small C++17 extension) that compares methods for estimating the frequency shift (Doppler) between a reference and a received signal from their cross-ambiguity function (CAF). All 12 methods share one call, `cafest.estimate(method, ref, rx, grid, ...)`, so they can be compared on accuracy and speed. The package also has a test signal generator, Cramér–Rao bounds and a YAML experiment config. CPU only. Details: [docs/OVERVIEW.md](docs/OVERVIEW.md), [docs/API.md](docs/API.md).

## Project layout

```
src/cafest/core/      public API (api.py), config, grid, peak search, signals, CRLB, backend.py
                      (the only place that calls NumPy/SciPy FFT and linear algebra), buildinfo
src/cafest/methods/   one module per method or group (flat; registry names are in docs/API.md)
src/cpp/              C++ extensions (_probe, _bank); element-wise stages only, no FFT / linear algebra
reference/            slow reference implementations written straight from the definitions; used by tests
tests/                pytest suite; tests/sanity/ = fast acceptance tests with known answers (marker `sanity`)
tools/                benchmarks/, checks/, experiments/: scripts, not part of the package
configs/              YAML experiment configuration
docs/                 only API.md and OVERVIEW.md are tracked
```

`build/`, `.venv/` and the other paths in `.gitignore` are local-only; never `git add -f` them.

Build and run: `uv sync && uv pip install .` (rebuilds the C++ extension; do it after any change in `src/cpp/`), then `uv run pytest`.

## Git

- Never commit unless the user explicitly asks. After finishing a task, leave the changes uncommitted and report what changed.
- Before committing, check the current branch with `git branch --show-current`.
- If the branch is `main` (or `master`) and there are uncommitted changes, create a new branch named after the changes (`feature/...`, `fix/...`, `chore/...`, kebab-case) and commit there.
- Exception: if the user explicitly asks to commit to `main`, commit to `main`.
- Commit messages: English, imperative mood, subject line up to 72 characters.
- Use the descriptive method names (`fft-unpadded`, `capon-sample`, ...) in code, docs and commit messages.

## Before every commit

There is no git hook, so run these yourself. CI (`.github/workflows/lint.yml`) runs the same checks. Tools: `pip install ruff clang-format clang-tidy` (versions are not pinned).

1. Python: `ruff check .` and `ruff format --check .`. Fix with `ruff check --fix .` and `ruff format .`.
2. C++ (when `src/cpp/` or `CMakeLists.txt` changed): `clang-format --dry-run -Werror $(git ls-files '*.cpp' '*.hpp' '*.h')` (fix with `-i`), then the wheel build with warnings as errors and clang-tidy:
   ```
   uv build --wheel --no-build-isolation -o build/lint-dist -C build-dir=build/lint -C cmake.define.CMAKE_EXPORT_COMPILE_COMMANDS=ON -C cmake.define.CMAKE_CXX_FLAGS=-Werror
   clang-tidy -p build/lint src/cpp/*.cpp
   ```
   On macOS, clang-tidy from pip also needs `--extra-arg=-isysroot$(xcrun --show-sdk-path)`.
3. `uv run pytest` (all) and `uv run pytest -m sanity` (fast check). Say in the report if something was not run.

If a check fails, fix the code and run it again; never commit while it fails.

## Code style

- Rules live in `ruff.toml`, `.clang-format` and `.clang-tidy`. Do not disable rules, add `noqa` comments or edit these files to make a check pass without asking me first.
- The tools already enforce: formatting (4 spaces, double quotes, line length 120), import order, `from __future__ import annotations`, type hints on every signature, `X | None` instead of `Optional`, naming (`snake_case`, `PascalCase`, `UPPER_CASE`; in C++ `kPascalCase` constants), a docstring on every public module/class/function, no direct `scipy` / `numpy.fft` / `numpy.linalg` imports outside `core/backend.py`, no `using namespace` in C++, no compiler warnings.

Not checked by the tools, follow by hand:

- A module starts with a one-line docstring that states the convention or purpose. A public function's docstring gives the convention that matters (sign of the frequency, grid ends included, units in Hz). Comments explain why, not what.
- Parameter objects are `@dataclass(frozen=True)`. Complex data is `complex128`.
- Heavy numerics (FFT, linear algebra, convolution, `@`) go through `core/backend.py`.
- Validate inputs and raise `ValueError` with a message that contains the offending values.
- No references to the thesis, formula numbers, or internal gate/deviation labels in code, docstrings, tests or commit messages; write plain explanations.
- C++17 (`CMAKE_CXX_STANDARD 17`, extensions off), `/W4` clean on MSVC (not run in CI), `std::size_t` for sizes and indices.
- Only element-wise stages live in C++; everything else stays in Python.
- Bindings are pybind11: take `py::array_t<..., py::array::c_style>`, check ndim/shape up front and throw `std::invalid_argument` with a clear message, never read out of bounds.
- Use `static_assert` for layout assumptions (for example `std::complex<double>` as two doubles). A short comment at the top of each C++ file states which stage it implements and the formula in plain form.
- A new extension is a new target in `CMakeLists.txt` with the same warning and install settings as the existing ones.

## Testing

- Any new logic must be covered by tests. A bug fix comes with a test that fails without the fix. A change without tests is not finished.
- Tests are in `tests/` (pytest, files `test_*.py`); fast acceptance tests with known answers are in `tests/sanity/` (marker `sanity`); long-running ones get the marker `slow`.
- New estimation logic must be compared with an independent slow implementation from `reference/`, not only with itself; add a reference there when none exists. New or changed C++ code is checked against a NumPy version of the same stage.
- Cover edge cases (short signals, grid ends, off-bin shifts, invalid input raising `ValueError`), not only the typical case. Seeds are fixed so that tests are reproducible.
- Never loosen a tolerance or an expectation just to get a green run; if a test fails, find the cause.
- If the public interface changes, bump `CONTRACT_VERSION`, regenerate `tests/contract_v1.json` (`python tools/checks/dump_contract.py > tests/contract_v1.json`) and update `docs/API.md` together with the code (`tests/test_api_contract.py` fails otherwise).

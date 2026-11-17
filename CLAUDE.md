# CLAUDE.md

## Project

`cafest` is a research library (pure Python 3.12, NumPy / SciPy) that compares methods for estimating the frequency shift (Doppler) between a reference and a received signal from their cross-ambiguity function (CAF). All 12 methods share one call, `cafest.estimate(method, ref, rx, grid, ...)`, so they can be compared on accuracy and speed. The package also has a test signal generator, Cramér–Rao bounds and a YAML experiment config. CPU only. Details: [docs/OVERVIEW.md](docs/OVERVIEW.md), [docs/API.md](docs/API.md).

## Project layout

```
src/cafest/core/      public API (api.py), config, grid, peak search, signals, CRLB, backend.py
                      (the only place that calls NumPy/SciPy FFT and linear algebra), buildinfo
src/cafest/methods/   one module per method or group (flat; registry names are in docs/API.md)
reference/            slow reference implementations written straight from the definitions; used by tests
tests/                pytest suite; tests/sanity/ = fast acceptance tests with known answers (marker `sanity`)
tools/                benchmarks/, checks/, experiments/: scripts, not part of the package
configs/              YAML experiment configuration
docs/                 only API.md and OVERVIEW.md are tracked
```

`build/`, `.venv/` and the other paths in `.gitignore` are local-only; never `git add -f` them.

Build and run: `uv sync && uv pip install .`, then `uv run pytest`. The wheel is pure Python (`uv build --wheel` gives one `py3-none-any` wheel).

## Git

- Never commit unless the user explicitly asks. After finishing a task, leave the changes uncommitted and report what changed.
- Before committing, check the current branch with `git branch --show-current`.
- If the branch is `main` (or `master`) and there are uncommitted changes, create a new branch named after the changes (`feature/...`, `fix/...`, `chore/...`, kebab-case) and commit there.
- Exception: if the user explicitly asks to commit to `main`, commit to `main`.
- Commit messages: English, imperative mood, subject line up to 72 characters.
- Use the descriptive method names (`fft-unpadded`, `capon-sample`, ...) in code, docs and commit messages.

## Before every commit

There is no git hook, so run these yourself. CI (`.github/workflows/lint.yml`) runs the same checks. Tool: `pip install ruff` (version is not pinned).

1. Python: `ruff check .` and `ruff format --check .`. Fix with `ruff check --fix .` and `ruff format .`.
2. `uv run pytest` (all) and `uv run pytest -m sanity` (fast check). Say in the report if something was not run.

If a check fails, fix the code and run it again; never commit while it fails.

## Code style

- Rules live in `ruff.toml`. Do not disable rules, add `noqa` comments or edit this file to make a check pass without asking me first.
- The tools already enforce: formatting (4 spaces, double quotes, line length 120), import order, `from __future__ import annotations`, type hints on every signature, `X | None` instead of `Optional`, naming (`snake_case`, `PascalCase`, `UPPER_CASE`), a docstring on every public module/class/function, no direct `scipy` / `numpy.fft` / `numpy.linalg` imports outside `core/backend.py`.

Not checked by the tools, follow by hand:

- A module starts with a one-line docstring that states the convention or purpose. A public function's docstring gives the convention that matters (sign of the frequency, grid ends included, units in Hz). Comments explain why, not what.
- Parameter objects are `@dataclass(frozen=True)`. Complex data is `complex128`.
- Heavy numerics (FFT, linear algebra, convolution, `@`) go through `core/backend.py`.
- Validate inputs and raise `ValueError` with a message that contains the offending values.
- No references to the thesis, formula numbers, or internal gate/deviation labels in code, docstrings, tests or commit messages; write plain explanations.

## Testing

- Any new logic must be covered by tests. A bug fix comes with a test that fails without the fix. A change without tests is not finished.
- Tests are in `tests/` (pytest, files `test_*.py`); fast acceptance tests with known answers are in `tests/sanity/` (marker `sanity`); long-running ones get the marker `slow`.
- New estimation logic must be compared with an independent slow implementation from `reference/`, not only with itself; add a reference there when none exists.
- Cover edge cases (short signals, grid ends, off-bin shifts, invalid input raising `ValueError`), not only the typical case. Seeds are fixed so that tests are reproducible.
- Never loosen a tolerance or an expectation just to get a green run; if a test fails, find the cause.
- If the public interface changes, bump `CONTRACT_VERSION`, regenerate `tests/contract_v1.json` (`python tools/checks/dump_contract.py > tests/contract_v1.json`) and update `docs/API.md` together with the code (`tests/test_api_contract.py` fails otherwise).

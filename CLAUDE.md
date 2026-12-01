# CLAUDE.md

## Project

`cafest` is a research library (pure Python, NumPy / SciPy) that compares methods for estimating the frequency shift (Doppler) between a reference and a received signal from their cross-ambiguity function (CAF). All 13 methods share one call, `cafest.estimate(method, ref, rx, grid, ...)`, so they can be compared on accuracy and speed. The package also has a test signal generator and Cramér–Rao bounds. CPU only. Details: [docs/OVERVIEW.md](docs/OVERVIEW.md), [docs/API.md](docs/API.md).

## Project layout

```
src/cafest/core/             public API (api.py), frequency grid, peak search, lag-window helpers
src/cafest/signals.py        test signal generator (MSK, PSK, QAM with noise)
src/cafest/crlb.py           Cramér–Rao bounds for the frequency of a tone
src/cafest/filter_bank.py    filter bank of the filterbank-* methods
src/cafest/pseudospectra.py  Capon and MUSIC pseudo-spectra (numerics of capon_music.py)
src/cafest/methods/          one module per method or group (flat; registry names are in docs/API.md)
reference/                   slow reference implementations written straight from the definitions, and helpers around
                             independent libraries (Spectrum); used by tests
tests/                       pytest suite; tests/sanity/ = fast acceptance tests with known answers (marker `sanity`)
tools/                       benchmarks/ (timing), experiments/ (parameter sweeps on your signals), docs/: scripts,
                             not part of the package
docs/                        API.md, OVERVIEW.md and img/ (the README figures) are tracked; the rest is local-only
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

There is no git hook, so run these yourself. CI runs ruff (`.github/workflows/lint.yml`) and the tests against the built wheel (`.github/workflows/wheel.yml`). Ruff is not a project dependency: `pip install ruff` (version is not pinned) or run it as `uvx ruff ...`.

1. Python: `ruff check .` and `ruff format --check .`. Fix with `ruff check --fix .` and `ruff format .`.
2. `uv run pytest` (all) and `uv run pytest -m sanity` (fast check). Say in the report if something was not run.

If a check fails, fix the code and run it again; never commit while it fails.

## Code style

- Rules live in `ruff.toml`. Do not disable rules, add `noqa` comments or edit this file to make a check pass without asking me first.
- The tools already enforce: formatting (4 spaces, double quotes, line length 120), import order, `from __future__ import annotations`, type hints on every signature, `X | None` instead of `Optional`, naming (`snake_case`, `PascalCase`, `UPPER_CASE`), a docstring on every public module/class/function.

Not checked by the tools, follow by hand:

- A module starts with a one-line docstring that states the convention or purpose. A public function's docstring gives the convention that matters (sign of the frequency, grid ends included, units in Hz). Comments explain why, not what.
- Parameter objects are `@dataclass(frozen=True)`. Complex data is `complex128`.
- Validate inputs and raise `ValueError` with a message that contains the offending values.
- No references to the thesis, formula numbers, or internal gate/deviation labels in code, docstrings, tests or commit messages; write plain explanations.

## Testing

- Any new logic must be covered by tests. A bug fix comes with a test that fails without the fix. A change without tests is not finished.
- Tests are in `tests/` (pytest, files `test_*.py`); fast acceptance tests with known answers are in `tests/sanity/` (marker `sanity`); long-running ones get the marker `slow`.
- New estimation logic must be compared with an independent slow implementation from `reference/`, not only with itself; add a reference there when none exists.
- Cover edge cases (short signals, grid ends, off-bin shifts, invalid input raising `ValueError`), not only the typical case. Seeds are fixed so that tests are reproducible.
- Never loosen a tolerance or an expectation just to get a green run; if a test fails, find the cause.

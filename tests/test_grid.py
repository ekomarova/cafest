"""GridSpec: the numbers are validated on construction; integer-ratio checks stay with the methods that need them."""

from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import pytest

import cafest
from cafest import GridSpec
from cafest.signals import SignalSpec, generate

FS = 600e3
VALID = {"fs": FS, "f_min": 0.0, "f_max": 3000.0, "df": 100.0}


def make(**changes: float) -> GridSpec:
    return GridSpec(**{**VALID, **changes})


@pytest.mark.parametrize("field", ["fs", "f_min", "f_max", "df"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_number_that_is_not_finite_is_rejected_and_named(field, value):
    with pytest.raises(ValueError, match=rf"GridSpec\.{field} must be finite, got {value}"):
        make(**{field: value})


@pytest.mark.parametrize("field", ["fs", "df"])
@pytest.mark.parametrize("value", [0.0, -1.0, -FS])
def test_a_sampling_rate_or_step_that_is_not_positive_is_rejected_with_its_value(field, value):
    with pytest.raises(ValueError, match=rf"GridSpec\.{field} must be > 0, got {re.escape(str(value))}"):
        make(**{field: value})


def test_f_min_above_f_max_is_rejected_with_both_values():
    with pytest.raises(ValueError, match=r"f_min must be <= f_max, got f_min=3000\.5, f_max=3000\.0"):
        make(f_min=3000.5, f_max=3000.0)


def test_validation_runs_again_when_a_grid_is_copied_with_replace():
    with pytest.raises(ValueError, match=r"GridSpec\.df must be > 0"):
        dataclasses.replace(make(), df=-100.0)


@pytest.mark.parametrize(
    "grid",
    [
        make(f_min=-3000.0, f_max=-100.0),  # a band below zero
        make(f_min=-1500.0, f_max=1500.0),  # a band around zero
        GridSpec(600_000, 0, 3000, 100),  # integers instead of floats
        make(f_min=490.0, f_max=490.0),  # one point
    ],
)
def test_valid_grids_are_accepted(grid):
    assert grid.n_points >= 1 and grid.freqs()[0] == grid.f_min and grid.freqs()[-1] == grid.f_max


def test_a_grid_of_one_point_has_one_frequency_and_czt_returns_it():
    g = make(f_min=490.0, f_max=490.0)
    assert g.n_points == 1 and g.freqs().tolist() == [490.0]
    p = generate(SignalSpec(n=500, shift=490.0), seed=1)
    assert cafest.estimate("czt", p.ref, p.rx, g).f_hat == 490.0


def test_span_that_is_not_a_multiple_of_df_is_accepted_but_has_no_grid_points():
    g = make(f_max=3050.0)  # (f_max - f_min) / df = 30.5
    with pytest.raises(ValueError, match=r"\(f_max - f_min\)/df = 30\.5 is not an integer"):
        _ = g.n_points
    with pytest.raises(ValueError, match="not an integer"):
        g.freqs()


def test_fs_over_df_that_is_not_an_integer_is_accepted_because_czt_does_not_need_it():
    df = 70.0
    g = GridSpec(FS, 0.0, 10 * df, df)  # fs/df = 8571.4...: no zero-padded FFT hits this grid, a czt does
    with pytest.raises(ValueError, match="fs/df"):
        _ = g.nfft
    shift = 7 * df  # a grid node, so the CAF peak is exactly there
    p = generate(SignalSpec(n=500, shift=shift), seed=1)
    assert cafest.estimate("czt", p.ref, p.rx, g).f_hat == shift
    assert np.isclose(g.freqs()[7], shift)

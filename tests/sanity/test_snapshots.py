"""Stored estimates of every method on fixed scenarios: detects accidental changes of results."""

from __future__ import annotations

import json

import numpy as np
import pytest
from make_snapshots import OUT, compute

STORED = json.loads(OUT.read_text()) if OUT.exists() else {}


@pytest.mark.skipif(not STORED, reason="no snapshot file")
@pytest.mark.parametrize("scenario", sorted(STORED))
def test_estimates_equal_the_stored_snapshot(scenario):
    now = compute_one(scenario)
    for method, (f, tau) in STORED[scenario].items():
        assert np.isclose(now[method][0], f, rtol=1e-9, atol=1e-9), (method, now[method][0], f)
        assert now[method][1] == tau, method


_cache = {}


def compute_one(scenario):
    if not _cache:
        _cache.update(compute())
    return _cache[scenario]

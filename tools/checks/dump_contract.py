"""Dump the frozen API contract (schema snapshot) to JSON: python tools/checks/dump_contract.py >
tests/contract_v1.json"""

from __future__ import annotations

import dataclasses
import inspect
import json

import cafest
from cafest.core import backend
from cafest.core import config as cfg
from cafest.core.api import Result, Stages
from cafest.core.grid import GridSpec
from cafest.core.signals import SignalSpec


def dataclass_fields(cls):
    return [f.name for f in dataclasses.fields(cls)]


def contract() -> dict:
    ec = cfg.ExperimentConfig
    return {
        "contract_version": cafest.CONTRACT_VERSION,
        "estimate_parameters": list(inspect.signature(cafest.estimate).parameters),
        "result_fields": dataclass_fields(Result),
        "stage_names": sorted(Stages().t),
        "counter_keys": sorted(backend.Counters().snapshot()),
        "diagnostics_common_keys": ["backend_counts", "implementation", "input_copied", "mode", "stage_time"],
        "diagnostics_unknown_delay_keys": ["caf_bytes", "lags", "n_lags"],
        "grid_spec_fields": dataclass_fields(GridSpec),
        "signal_spec_fields": dataclass_fields(SignalSpec),
        "config": {
            "top_level": dataclass_fields(ec),
            "signal": dataclass_fields(cfg.SignalCfg),
            "grid": dataclass_fields(cfg.GridCfg),
            "refine": dataclass_fields(cfg.RefineCfg),
            "unknown_delay": dataclass_fields(cfg.UnknownDelayCfg),
            "backend": dataclass_fields(cfg.BackendCfg),
            "method": dataclass_fields(cfg.MethodCfg),
        },
        "methods": {
            n: {"implementation": m.implementation, "modes": list(m.modes), "refine": m.refine}
            for n, m in sorted(cafest.list_methods().items())
        },
    }


if __name__ == "__main__":
    print(json.dumps(contract(), indent=1, sort_keys=True))

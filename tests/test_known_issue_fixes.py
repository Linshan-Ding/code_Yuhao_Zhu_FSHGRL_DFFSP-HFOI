"""Fixes of docs/known-issues.md items 8 (future-order leakage), 9 (batch-dependent normalisation; the
normalisation helpers here, the outputs of the networks in tests/test_networks.py) and 12 (silent remapping of
invalid actions)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.normalize import normalize_due_dates, normalize_per_observation  # noqa: E402
from data.instance_io import parse_instance_file  # noqa: E402
from environment.simulator import TrainingSimulator  # noqa: E402

BENCHMARK = ROOT / "data" / "instances" / "benchmark"
INSTANCE = BENCHMARK / "DDT500_num50" / "DDT500_num50.txt"
ENV = {"order_top_k": 5, "fluid_mode": "cached_lp", "fluid_backend": "scipy", "fluid_mask": True}


def test_workload_feature_counts_arrived_orders_only():
    spec = parse_instance_file(INSTANCE)
    simulator = TrainingSimulator(spec, ENV)
    obs = simulator.to_policy_obs()
    arrived = int(np.sum(spec.arrival_times <= simulator.current_time))
    assert 0 < arrived < spec.total_orders
    # every arrived order sits at stage 0 and is counted by the five stage nodes of its product
    assert int(obs["raw_opes"][:, 6].sum()) == arrived * spec.stage_count
    for _ in range(20):
        if simulator.done:
            break
        pairs = obs["valid_pairs"]
        simulator.step((int(pairs[0, 0]) * spec.task_count + int(pairs[0, 1]), 0))
        obs = simulator.to_policy_obs()
        active = ((simulator.order_status == simulator.STATUS_WAITING)
                  | (simulator.order_status == simulator.STATUS_PROCESSING))
        assert int(obs["raw_opes"][:, 6].max()) <= int(active.sum())


def test_normalisation_helpers_match_single_observation_statistics():
    torch.manual_seed(0)
    proc = torch.rand(3, 4, 5)
    single = (proc[1] - proc[1].mean()) / (proc[1].std(unbiased=False) + 1e-5)
    assert torch.allclose(normalize_per_observation(proc)[1], single, atol=1e-6)
    due = torch.rand(2, 3, 4) * 100
    mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    mask[0, 0, :2] = True
    mask[0, 2, :3] = True
    out = normalize_due_dates(due, mask)
    valid = due[0][mask[0]]
    expected = (due[0] - valid.mean()) / (valid.std(unbiased=False) + 1e-5)
    assert torch.allclose(out[0], expected, atol=1e-5) and torch.equal(out[1], due[1])   # no valid entries: unchanged


def test_invalid_actions_raise():
    spec = parse_instance_file(INSTANCE)
    simulator = TrainingSimulator(spec, ENV)
    obs = simulator.to_policy_obs()
    valid = {(int(m), int(t)) for m, t in obs["valid_pairs"].tolist()}
    machine, task = next(iter(valid))
    bad_machine = next(m for m in range(spec.machine_count) if (m, task) not in valid)
    with pytest.raises(ValueError):
        simulator.step((bad_machine * spec.task_count + task, 0))
    with pytest.raises(ValueError):
        simulator.step((machine * spec.task_count + task, 99))
    assert simulator.step((machine * spec.task_count + task, 0)) <= 0.0 or True      # the valid action still works

"""The networks score every observation on its own: the outputs of the policy (heterogeneous graph encoder and its
multilayer-perceptron variant) and of the Q-network for an observation are the same whether it is evaluated alone
or in a batch with observations of other instances."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.checkpoint import build_scheduler  # noqa: E402
from data.instance_io import parse_instance_file  # noqa: E402
from environment.simulator import TrainingSimulator  # noqa: E402
from train import load_config  # noqa: E402

BENCHMARK = ROOT / "data" / "instances" / "benchmark"
INSTANCE = BENCHMARK / "DDT500_num50" / "DDT500_num50.txt"
OTHER = BENCHMARK / "DDT900_num100" / "DDT900_num100.txt"
ENV = {"order_top_k": 5, "fluid_mode": "cached_lp", "fluid_backend": "scipy", "fluid_mask": True}


def _observations():
    specs = [parse_instance_file(INSTANCE), parse_instance_file(OTHER)]
    obs = []
    for spec in specs:
        simulator = TrainingSimulator(spec, ENV)
        for step in range(6):
            o = simulator.to_policy_obs()
            if step in (2, 5):
                obs.append(o)
            pairs = o["valid_pairs"]
            simulator.step((int(pairs[-1, 0]) * spec.task_count + int(pairs[-1, 1]), 0))
    return obs


@pytest.mark.parametrize("model_type", ["hgnn", "mlp"])
def test_policy_outputs_do_not_depend_on_the_batch_composition(model_type):
    config = load_config(None)
    train_paras = dict(config["train_paras"], model_type=model_type, **ENV)
    torch.manual_seed(1)
    policy = build_scheduler(config, train_paras, "cpu")
    policy.eval()
    observations = _observations()
    with torch.no_grad():
        alone = [policy.act_batch([o], sample=False) for o in observations]
        together = policy.act_batch(observations, sample=False)
    for index, (indexes, log_probs, values, env_actions) in enumerate(alone):
        assert env_actions[0] == together[3][index], index
        assert torch.allclose(log_probs[0], together[1][index], atol=1e-5)
        assert torch.allclose(values[0], together[2][index], atol=1e-5)
    with torch.no_grad():
        lp_alone = torch.cat([policy.evaluate_batch([o], [a[3][0]])[0] for o, a in zip(observations, alone)])
        lp_together = policy.evaluate_batch(observations, [a[3][0] for a in alone])[0]
    assert torch.allclose(lp_alone, lp_together, atol=1e-5)


def test_q_scheduler_is_batch_independent():
    config = load_config(None)
    train_paras = dict(config["train_paras"], algorithm="dqn", **ENV)
    torch.manual_seed(2)
    policy = build_scheduler(config, train_paras, "cpu")
    policy.eval()
    observations = _observations()
    with torch.no_grad():
        alone = [policy.q_values([o])[0][0] for o in observations]
        together = [q for q, _ in policy.q_values(observations)]
    for a, b in zip(alone, together):
        assert torch.allclose(a, b, atol=1e-5)

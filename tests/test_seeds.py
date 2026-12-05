"""Seed replication: run and seed conventions of the scripts, recorded evaluations kept without checkpoints,
stable CSV writing, the code fingerprint, the policy export and the statistics, tables and figures of
result/seeds.py on a synthetic tree of runs with hand-computed values."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts", ROOT / "paper_assets" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from result.csvio import same_table, write_csv_stable  # noqa: E402
from result.logger import code_fingerprint, fingerprint_files  # noqa: E402
from result.seeds import (aggregate_seeds, bootstrap_interval, check_inventory, config_diff, factorial_effects,  # noqa: E402
                          mask_switch_table, pairings, run_inventory, run_points, seed_paired, seed_summary,
                          training_curves, training_window_tables)

S = 10                                               # orders per synthetic instance
INSTANCES = [("DDT500_num10", 500), ("DDT900_num10", 900), ("DDT1600_num10", 1600)]
# completed orders per (method, run) on the three instances; run means are sums / 30
COMPLETED = {("ours", 1): [6, 7, 8], ("ours", 2): [7, 7, 8], ("ours", 3): [6, 8, 9],
             ("nm", 1): [5, 6, 7], ("nm", 2): [6, 7, 7], ("nm", 3): [4, 6, 8],
             ("nfe", 1): [5, 5, 6], ("nfe", 2): [5, 6, 6], ("nfe", 3): [4, 5, 6],
             ("nf", 1): [4, 5, 6], ("nf", 2): [4, 4, 5], ("nf", 3): [5, 5, 5]}
RULE = {"fifo": [5, 6, 6]}
METHODS = ["ours", "nm", "nfe", "nf"]
MASKED = {"ours", "nfe"}


def _eval_rows(method, run_id, completed, decode="greedy", pairs=(4.0, 3.9)):
    return [{"instance_id": iid, "method": method, "run_id": run_id, "tier": "benchmark", "scale": S, "ddt": ddt,
             "decode": decode, "episode": 0, "fulfillment_rate": c / S, "completed": c, "discarded": S - c,
             "total_orders": S, "obj_model": 1 - c / S, "decision_count": 20, "infer_time_ms": 100.0,
             "candidate_pairs_mean": pairs[0], "masked_pairs_mean": pairs[1], "mask_fallback_rate": 0.0}
            for (iid, ddt), c in zip(INSTANCES, completed)]


def _tree(root: Path, seeds=None, paras=None) -> Path:
    """result-like tree: four methods x three runs (snapshot, meta, curve, log, eval) and the merged records."""
    rows = []
    for (method, run), completed in COMPLETED.items():
        run_dir = root / method / f"run{run}"
        run_dir.mkdir(parents=True)
        train_paras = {"fluid_mask": method in MASKED, "fluid_mask_threshold": 1e-5, "num_envs": 2, "lr": 3e-4,
                       "experiment_name": f"label-{run}", "update_device": "cuda:0" if run == 1 else "cpu"}
        train_paras.update((paras or {}).get((method, run), {}))
        seed = (seeds or {}).get((method, run), run)
        (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(
            {"seed": seed, "python": "3.10", "torch": "2.1.2", "train_paras": train_paras}), encoding="utf-8")
        (run_dir / "train_meta.yaml").write_text(yaml.safe_dump(
            {"stop_reason": "max_iterations", "last_iteration": 3, "start_iteration": 0, "wall_time_s": 7200.0,
             "best_val_iteration": 2, "best_val_fulfillment": 0.5}), encoding="utf-8")
        level = sum(completed) / (len(completed) * S)
        epochs = np.arange(4)
        pd.DataFrame({"epoch": epochs, "instance_id": [f"TRN{e}" for e in epochs],
                      "obj": 1 - (level + 0.01 * epochs), "obj_best": 0.5, "gap": np.nan, "feasible": True,
                      "wall_time_s": 10.0 * epochs}).to_csv(run_dir / "curve.csv", index=False)
        pd.DataFrame({"epoch": epochs, "env_steps": [40, 80, 120, 160], "candidate_pairs_mean": 4.0,
                      "masked_pairs_mean": 3.9 if method in MASKED else 4.0}).to_csv(run_dir / "log.csv", index=False)
        own = _eval_rows(method, f"run{run}", completed, pairs=(4.0, 3.9) if method in MASKED else (4.0, 4.0))
        own += _eval_rows(method, f"run{run}", [max(c - 1, 0) for c in completed], decode="sample")
        pd.DataFrame(own).to_csv(run_dir / "eval_results.csv", index=False)
        rows += own
    for rule, completed in RULE.items():
        rows += _eval_rows(rule, "run1", completed, decode="rule")
    (root / "seeds").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(root / "seeds" / "eval_results.csv", index=False)
    return root / "seeds" / "eval_results.csv"


# ------------------------------------------------------------------ scripts: runs, seeds, jobs

def test_every_run_has_its_own_recorded_seed(monkeypatch):
    import _bootstrap

    monkeypatch.setattr(sys, "argv", ["x"])
    assert _bootstrap.run_indices(3) == [1, 2, 3] and _bootstrap.run_indices([3, 2]) == [2, 3]
    assert [_bootstrap.seed_args(k) for k in (1, 2, 3)] == [["--seed", "1"], ["--seed", "2"], ["--seed", "3"]]
    jobs = _bootstrap.pool_jobs("nm", ["configs/ablation/nf_mask.yaml"], [2, 3])
    assert [j.name for j in jobs] == ["nm/run2", "nm/run3"]
    for job, seed in zip(jobs, ("2", "3")):
        assert job.cmd[job.cmd.index("--seed") + 1] == seed and "configs/ablation/nf_mask.yaml" in job.cmd
    assert _bootstrap.base_runs("ours") == [1] and _bootstrap.base_runs("hsddqn") == [1]
    cfg = _bootstrap.replication_cfg()
    assert cfg["runs"] == [2, 3] and cfg["curve_window"] == [500, 1000]
    assert sorted(cfg["methods"]) == sorted(_bootstrap.PAPER_METHODS) and len(cfg["methods"]) == 8
    assert set(cfg["methods"]) <= set(_bootstrap.METHOD_CONFIGS)
    for overlays in _bootstrap.METHOD_CONFIGS.values():
        assert all((ROOT / name).exists() for name in overlays)


def test_replication_matrix_and_its_split_over_three_machines(monkeypatch):
    """The launch order and the three-machine split documented in docs/reproduce.md section 10."""
    import _bootstrap

    monkeypatch.setattr(sys, "argv", ["x"])
    cfg = _bootstrap.replication_cfg()
    matrix = _bootstrap.replication_jobs(cfg["methods"], cfg["runs"])
    names = [job.name for job in matrix]
    assert names == ["ours/run2", "nm/run2", "nfe/run2", "nf/run2", "ours/run3", "nm/run3", "nfe/run3", "nf/run3",
                     "na/run2", "ng/run2", "hgnn_ppo/run2", "hsddqn/run2", "na/run3", "ng/run3", "hgnn_ppo/run3",
                     "hsddqn/run3"]
    for job in matrix:
        method, run = job.name.split("/")
        assert job.cmd[job.cmd.index("--seed") + 1] == run.replace("run", "")
        assert all(overlay in job.cmd for overlay in _bootstrap.METHOD_CONFIGS[method])
    assert [j.name for j in _bootstrap.take_part(matrix, (1, 3))] == ["ours/run2", "nf/run2", "nfe/run3", "ng/run2", "na/run3", "hsddqn/run3"]
    assert [j.name for j in _bootstrap.take_part(matrix, (2, 3))] == ["nm/run2", "ours/run3", "nf/run3", "hgnn_ppo/run2", "ng/run3"]
    assert [j.name for j in _bootstrap.take_part(matrix, (3, 3))] == ["nfe/run2", "nm/run3", "na/run2", "hsddqn/run2", "hgnn_ppo/run3"]
    smoke = _bootstrap.replication_jobs(["ours", "nm"], [1, 2], prefix="smoke/", overlays=["configs/smoke.yaml"], extra_args=["--smoke"])
    assert [j.name for j in smoke] == ["smoke/ours/run1", "smoke/nm/run1", "smoke/ours/run2", "smoke/nm/run2"]
    assert "--smoke" in smoke[0].cmd and "configs/smoke.yaml" in smoke[0].cmd


def test_machine_part_splits_the_matrix(monkeypatch):
    import _bootstrap

    jobs = list(range(16))
    monkeypatch.setattr(sys, "argv", ["x"])
    assert _bootstrap.machine_part() == (1, 1) and _bootstrap.take_part(jobs) == jobs
    parts = []
    for index in (1, 2, 3):
        monkeypatch.setattr(sys, "argv", ["x", "3", "--part", f"{index}/3"])
        assert _bootstrap.requested_workers(2) == 3                  # the integer is still the concurrency
        parts.append(_bootstrap.take_part(jobs))
    assert sorted(sum(parts, [])) == jobs and [len(p) for p in parts] == [6, 5, 5]
    monkeypatch.setattr(sys, "argv", ["x", "--part", "4/3"])
    with pytest.raises(SystemExit):
        _bootstrap.machine_part()


def test_interrupted_run_is_not_finished(tmp_path):
    import _bootstrap

    run_dir = tmp_path / "ours" / "run2"
    run_dir.mkdir(parents=True)
    job = _bootstrap.Job("x", ["python"], output=run_dir / "train_meta.yaml", complete=lambda: _bootstrap.run_complete(run_dir))
    assert not _bootstrap.run_complete(run_dir) and not job.finished()
    (run_dir / "train_meta.yaml").write_text("stop_reason: interrupted\n", encoding="utf-8")
    assert not _bootstrap.run_complete(run_dir) and not job.finished()       # the file exists, the run is not done
    (run_dir / "train_meta.yaml").write_text("stop_reason: max_iterations\n", encoding="utf-8")
    assert _bootstrap.run_complete(run_dir) and job.finished()
    assert _bootstrap.Job("y", ["python"], output=run_dir / "train_meta.yaml").finished()       # product test


def test_recorded_evaluation_is_kept_without_checkpoint(tmp_path):
    import _bootstrap

    recorded, pending, absent = tmp_path / "run1", tmp_path / "run2", tmp_path / "run3"
    for folder in (recorded, pending, absent):
        folder.mkdir()
    (recorded / "eval_results.csv").write_text("a\n1\n", encoding="utf-8")       # records, no checkpoint
    (pending / "best_val_checkpoint.pt").write_bytes(b"x")
    assert _bootstrap.plan_evaluations([recorded, pending, absent], "best_val_checkpoint.pt") == \
        ([recorded], [pending], [absent])


def test_base_experiment_files_stay_as_recorded():
    """The repository holds run 1 of every method with its evaluation records and without checkpoints."""
    import _bootstrap

    for method in _bootstrap.PAPER_METHODS:
        run_dir = ROOT / "result" / method / "run1"
        assert _bootstrap.run_complete(run_dir), method
        recorded, pending, missing = _bootstrap.plan_evaluations([run_dir], "best_val_checkpoint.pt")
        assert recorded == [run_dir] and not pending and not missing
        snapshot = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert snapshot["seed"] == 1


def test_current_configuration_equals_the_recorded_one_of_run_1():
    """A new run of a method gets the training parameters recorded for its run 1: the runs differ in the seed."""
    import _bootstrap
    from train import load_config

    for method in _bootstrap.PAPER_METHODS:
        snapshot = yaml.safe_load((ROOT / "result" / method / "run1" / "config_snapshot.yaml").read_text(encoding="utf-8"))
        current = load_config([ROOT / name for name in _bootstrap.CONFIGS + _bootstrap.METHOD_CONFIGS[method]])
        assert config_diff(snapshot["train_paras"], dict(current["train_paras"])) == {}, method


# ------------------------------------------------------------------ files

def test_write_csv_stable_keeps_an_equal_file(tmp_path):
    path = tmp_path / "t.csv"
    frame = pd.DataFrame({"name": ["a", "b"], "value": [0.1 + 0.2, 1.0], "flag": [True, False], "empty": [None, None]})
    assert write_csv_stable(frame, path)
    path.write_text(path.read_text(encoding="utf-8").replace("0.30000000000000004", "0.3"), encoding="utf-8")
    before = path.read_bytes()
    assert not write_csv_stable(frame, path) and path.read_bytes() == before          # round-off only: kept
    changed = frame.assign(value=[0.31, 1.0])
    assert write_csv_stable(changed, path) and path.read_bytes() != before            # a value changed: written
    assert write_csv_stable(pd.concat([changed, changed]), path)                      # rows added: written
    assert not same_table(frame, frame.rename(columns={"value": "v"}))
    assert not same_table(frame, frame.assign(name=["a", "c"]))


def test_code_fingerprint_follows_the_code_only(tmp_path):
    files = fingerprint_files(ROOT)
    assert "train.py" in files and "environment/simulator.py" in files and "agent/ppo.py" in files
    assert not [name for name in files if name.startswith(("tests/", "scripts/", "paper_assets/", "tools/"))]
    assert code_fingerprint(ROOT) == code_fingerprint(ROOT) and len(code_fingerprint(ROOT)) == 64
    for name in ("train.py", "agent/a.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x = 1\n")
    first = code_fingerprint(tmp_path)
    (tmp_path / "agent" / "a.py").write_bytes(b"x = 1\r\n")                    # line endings do not count
    assert code_fingerprint(tmp_path) == first
    (tmp_path / "notes.py").write_bytes(b"y = 2\n")                           # nor do files outside the code set
    assert code_fingerprint(tmp_path) == first
    (tmp_path / "agent" / "a.py").write_bytes(b"x = 2\n")
    assert code_fingerprint(tmp_path) != first


def test_export_policy_drops_the_training_state(tmp_path):
    import torch

    from agent.checkpoint import export_policy, load_policy_state

    weights = {"layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    checkpoint = tmp_path / "best_val_checkpoint.pt"
    torch.save({"iteration": 7, "best_fulfillment_rate": 0.4, "policy": weights, "policy_old": weights,
                "optimizer": {"state": {0: torch.zeros(1000)}}, "train_paras": {"lr": 1e-3}, "config": {"k": 1}}, checkpoint)
    out = export_policy(checkpoint)
    assert out == tmp_path / "policy.pt" and out.stat().st_size < checkpoint.stat().st_size
    data = torch.load(out, map_location="cpu", weights_only=False)
    assert set(data) == {"policy", "config", "train_paras", "iteration", "best_fulfillment_rate"}
    bundle = load_policy_state(out, torch.device("cpu"))
    assert bundle["iteration"] == 7 and bundle["config"] == {"k": 1} and bundle["train_paras"] == {"lr": 1e-3}
    assert torch.equal(bundle["policy"]["layer.weight"], weights["layer.weight"])


# ------------------------------------------------------------------ statistics

def test_inventory_rejects_runs_that_are_not_a_seed_replication(tmp_path):
    _tree(tmp_path / "ok")
    inventory = run_inventory(tmp_path / "ok", METHODS, [1, 2, 3])
    assert len(inventory) == 12 and inventory["complete"].all() and inventory["config_equals_first_run"].all()
    assert check_inventory(inventory) == []                    # labels and devices differ, the configuration does not
    _tree(tmp_path / "seed", seeds={("nm", 3): 2})
    problems = check_inventory(run_inventory(tmp_path / "seed", METHODS, [1, 2, 3]))
    assert any("nm/run3" in p and "run index" in p for p in problems) and any("more than one run" in p for p in problems)
    _tree(tmp_path / "config", paras={("nf", 2): {"lr": 1e-3}})
    problems = check_inventory(run_inventory(tmp_path / "config", METHODS, [1, 2, 3]))
    assert len(problems) == 1 and "nf/run2" in problems[0] and "lr" in problems[0]
    with pytest.raises(SystemExit):
        aggregate_seeds(tmp_path / "config", tmp_path / "config" / "seeds" / "eval_results.csv",
                        tmp_path / "config" / "seeds", METHODS, [1, 2, 3], window=(0, 4))
    assert config_diff({"lr": 1, "viz": True, "resume": "auto"}, {"lr": 1, "viz": False, "resume": "none"}) == {}
    assert config_diff({"lr": 1}, {"lr": 2, "new": 0}) == {"lr": (1, 2), "new": ("<absent>", 0)}


def test_seed_summary_and_paired_values(tmp_path):
    eval_path = _tree(tmp_path)
    points = run_points(pd.read_csv(eval_path), METHODS)
    assert set(points[points["method"] == "fifo"]["run_id"]) == {"rule"}
    summary = seed_summary(points, METHODS, [1, 2, 3])
    greedy = summary[(summary["decode"] == "greedy")].set_index("method")
    ours = np.array([21, 22, 23]) / 30.0
    assert greedy.loc["ours", ["run1", "run2", "run3"]].tolist() == pytest.approx(ours.tolist())
    assert greedy.loc["ours", "mean"] == pytest.approx(ours.mean()) and greedy.loc["ours", "std"] == pytest.approx(ours.std(ddof=1))
    assert greedy.loc["fifo", "mean"] == pytest.approx(17 / 30) and np.isnan(greedy.loc["fifo", "std"]) and greedy.loc["fifo", "kind"] == "rule"
    sampled = summary[(summary["decode"] == "sample")].set_index("method")
    assert sampled.loc["ours", "run1"] == pytest.approx(18 / 30)

    paired = seed_paired(points, "benchmark", "ours", METHODS, [1, 2, 3]).set_index("comparator")
    nm = np.array([18, 20, 18]) / 30.0
    row = paired.loc["nm"]
    assert [row[f"delta_run{k}_pp"] for k in (1, 2, 3)] == pytest.approx(((ours - nm) * 100).tolist())
    assert row["delta_mean_pp"] == pytest.approx((ours.mean() - nm.mean()) * 100) and row["runs_positive"] == 3
    assert (row["pairings"], row["pairings_positive"]) == (9, 9) and bool(row["ranges_separated"])
    assert row["pairing_min_pp"] == pytest.approx((21 - 20) / 30 * 100) and row["pairing_max_pp"] == pytest.approx((23 - 18) / 30 * 100)
    assert row["wtl_run1"] == "3/0/0" and row["wtl_run2"] == "2/1/0"
    # per-instance means over the runs: ours (19/30, 22/30, 25/30), nm (15/30, 19/30, 22/30) -> three wins
    assert (row["n"], row["wins"], row["ties"], row["losses"]) == (3, 3, 0, 0) and row["p_value"] == pytest.approx(0.25)
    rule = paired.loc["fifo"]
    assert rule["kind"] == "rule" and rule["pairings"] == 3 and rule["delta_run2_pp"] == pytest.approx((22 - 17) / 30 * 100)
    assert (paired["p_holm"] >= paired["p_value"] - 1e-12).all()


def test_pairings_and_factorial_effects():
    assert pairings([0.5, 0.6], [0.55]) == {"pairs": 2, "positive": 1, "min_pp": pytest.approx(-5.0), "max_pp": pytest.approx(5.0)}
    assert pairings([np.nan], [0.5])["pairs"] == 0
    matrix = pd.DataFrame({"run1": {"ours": 0.50, "nm": 0.44, "nfe": 0.43, "nf": 0.42},
                           "run2": {"ours": 0.48, "nm": 0.45, "nfe": 0.41, "nf": 0.43}})
    table = factorial_effects({"benchmark_greedy": matrix}, [1, 2]).set_index("effect")
    assert table.loc["mask_with_features", ["delta_run1_pp", "delta_run2_pp"]].tolist() == pytest.approx([6.0, 3.0])
    assert table.loc["mask_without_features", "delta_mean_pp"] == pytest.approx(-0.5)
    assert table.loc["features_with_mask", "delta_mean_pp"] == pytest.approx(7.0)
    assert table.loc["features_without_mask", "delta_mean_pp"] == pytest.approx(2.0)
    assert table.loc["fluid_guidance", "delta_mean_pp"] == pytest.approx(6.5)
    assert table.loc["interaction", ["delta_run1_pp", "delta_run2_pp"]].tolist() == pytest.approx([5.0, 5.0])
    assert table.loc["mask_without_features", "pairings_positive"] == 1 and table.loc["mask_with_features", "pairings"] == 4
    partial = factorial_effects({"training_window": matrix.drop(index=["nfe", "nf"])}, [1, 2])
    assert partial["effect"].tolist() == ["mask_with_features"]            # only the effects whose methods exist


def test_training_window_readout(tmp_path):
    _tree(tmp_path)
    curves = training_curves(tmp_path, METHODS, [1, 2, 3])
    assert len(curves) == 12 * 4 and set(curves["instance_id"]) == {"TRN0", "TRN1", "TRN2", "TRN3"}
    window, paired = training_window_tables(curves, (2, 4), "ours", METHODS, [1, 2, 3])
    ours = window.set_index("method").loc["ours"]
    assert ours["run1"] == pytest.approx(21 / 30 + 0.025) and ours["n_iterations"] == 2      # mean of epochs 2 and 3
    row = paired.set_index("comparator").loc["nm"]
    assert row["delta_run1_pp"] == pytest.approx((21 - 18) / 30 * 100) and row["wtl_run1"] == "2/0/0"
    assert bool(row["same_instances_run1"]) and row["pairings_positive"] == 9
    assert row["ci_low_run1_pp"] == pytest.approx(row["delta_run1_pp"]) and row["ci_high_run1_pp"] == pytest.approx(row["delta_run1_pp"])
    low, high = bootstrap_interval(np.array([0.0, 1.0] * 50))
    assert 0.35 < low < 0.5 < high < 0.65
    assert (low, high) == bootstrap_interval(np.array([0.0, 1.0] * 50))               # fixed seed: reproducible
    assert all(np.isnan(v) for v in bootstrap_interval([1.0]))                        # one observation: no interval


def test_aggregate_seeds_writes_every_table_and_the_tables_and_figures_follow(tmp_path, monkeypatch):
    eval_path = _tree(tmp_path)
    written = aggregate_seeds(tmp_path, eval_path, tmp_path / "seeds", METHODS, [1, 2, 3], window=(0, 4))
    assert set(written) == {"runs", "integer_check", "seed_summary", "seed_per_instance", "seed_paired", "seed_friedman",
                            "seed_training_window", "seed_training_paired", "seed_training_curve", "seed_factorial",
                            "seed_mask_stats"}
    check = pd.read_csv(written["integer_check"])
    assert check["ok"].all() and "ours/run2" in set(check["method"])
    mask = pd.read_csv(written["seed_mask_stats"])
    assert set(mask["method"]) == MASKED and len(mask) == 6
    first = mask.iloc[0]
    assert first["train_pruned_pct_mean"] == pytest.approx(2.5) and first["train_removed_pairs_per_episode"] == pytest.approx(0.1 * 40 / 2)
    assert first["eval_removed_pairs_per_episode"] == pytest.approx(0.1 * 20) and first["eval_episodes_with_removal"] == 3
    factorial = pd.read_csv(written["seed_factorial"])
    assert set(factorial["readout"]) == {"benchmark_greedy", "benchmark_sampled", "training_window"}
    before = {name: path.read_bytes() for name, path in written.items()}
    aggregate_seeds(tmp_path, eval_path, tmp_path / "seeds", METHODS, [1, 2, 3], window=(0, 4))
    assert before == {name: path.read_bytes() for name, path in written.items()}          # a re-run changes nothing

    monkeypatch.setenv("FSHGRL_RESULT_DIR", str(tmp_path))
    monkeypatch.setenv("FSHGRL_TABLE_DIR", str(tmp_path / "tables"))
    monkeypatch.setenv("FSHGRL_FIG_DIR", str(tmp_path / "figures"))
    for name in ("make_tables", "make_seed_tables"):
        sys.modules.pop(name, None)
    tables = importlib.import_module("make_seed_tables")
    tables.main()
    replication = (tmp_path / "tables" / "seed_replication.tex").read_text(encoding="utf-8")
    assert "Seed 1 & Seed 2 & Seed 3 & Mean & SD" in replication and "FSHGRL-NM & 0.6000 & 0.6667 & 0.6000" in replication
    assert "3/3 & 9/9" in replication and "FIFO & -- & -- & -- & 0.5667" in replication
    factorial_tex = (tmp_path / "tables" / "seed_factorial.tex").read_text(encoding="utf-8")
    assert "\\multicolumn{4}{c}{Test configurations, greedy decoding}" in factorial_tex and "Interaction" in factorial_tex
    for name in ("seed_paired", "seed_training_window", "seed_mask_statistics", "seed_per_instance", "seed_runs"):
        assert (tmp_path / "tables" / f"{name}.tex").exists() and (tmp_path / "tables" / f"{name}.csv").exists(), name
    assert not (tmp_path / "tables" / "seed_mask_switch.tex").exists()                 # the optional diagnostic was not run
    summary = (tmp_path / "tables" / "seed_mask_summary.tex").read_text(encoding="utf-8")
    assert "Quantity & Seed 1 & Seed 2 & Seed 3" in summary and "Pruned pairs (\\%) & 2.50 & 2.50 & 2.50" in summary
    assert "Configurations with a changed greedy episode & -- & -- & --" in summary   # no mask-switch record: dashes
    pd.DataFrame([{"run_id": "run2", "instance_id": "all", "same_greedy": 2, "n_instances": 3, "eta_on": 0.7, "eta_off": 0.6,
                   "sampled_on": 0.6, "sampled_off": 0.5}]).to_csv(tmp_path / "seeds" / "mask_switch.csv", index=False)
    tables.seed_mask_summary()
    summary = (tmp_path / "tables" / "seed_mask_summary.tex").read_text(encoding="utf-8")
    assert "Configurations with a changed greedy episode & -- & 1 of 3 & --" in summary
    assert "Greedy $\\eta$ (mask on / off) & -- & 0.7000 / 0.6000 & --" in summary
    (tmp_path / "seeds" / "mask_switch.csv").unlink()
    (tmp_path / "tables" / "seed_mask_switch.tex").unlink(missing_ok=True)

    figures = tmp_path / "paper_assets_figures"
    sys.path.insert(0, str(ROOT / "paper_assets" / "figures" / "src"))
    try:
        for name in ("_common", "fig_seed_replication", "fig_seed_training"):
            sys.modules.pop(name, None)
        importlib.import_module("fig_seed_replication").main()
        importlib.import_module("fig_seed_training").main()
    finally:
        sys.path.remove(str(ROOT / "paper_assets" / "figures" / "src"))
        for name in ("_common", "fig_seed_replication", "fig_seed_training", "make_tables", "make_seed_tables"):
            sys.modules.pop(name, None)
    assert not figures.exists()
    for stem in ("seed_replication", "seed_training_fluid"):
        assert (tmp_path / "figures" / f"{stem}.pdf").stat().st_size > 1000 and (tmp_path / "figures" / f"{stem}.png").exists()


def test_incomplete_replication_uses_the_runs_that_exist(tmp_path):
    eval_path = _tree(tmp_path)
    import shutil

    shutil.rmtree(tmp_path / "nf" / "run3")
    frame = pd.read_csv(eval_path)
    frame[~((frame["method"] == "nf") & (frame["run_id"] == "run3"))].to_csv(eval_path, index=False)
    written = aggregate_seeds(tmp_path, eval_path, tmp_path / "seeds", METHODS, [1, 2, 3], window=(0, 4))
    inventory = pd.read_csv(written["runs"])
    missing = inventory[(inventory["method"] == "nf") & (inventory["run_id"] == "run3")].iloc[0]
    assert not missing["present"] and not missing["complete"]
    summary = pd.read_csv(written["seed_summary"])
    nf = summary[(summary["method"] == "nf") & (summary["decode"] == "greedy")].iloc[0]
    assert nf["n_runs"] == 2 and np.isnan(nf["run3"]) and nf["mean"] == pytest.approx((15 + 13) / 60)
    paired = pd.read_csv(written["seed_paired"]).set_index("comparator")
    assert paired.loc["nf", "runs_compared"] == 2 and paired.loc["nf", "pairings"] == 6 and np.isnan(paired.loc["nf", "delta_run3_pp"])


def test_mask_switch_table():
    on = pd.DataFrame(_eval_rows("ours", "run2", [6, 7, 8]) + _eval_rows("ours", "run2", [5, 6, 7], decode="sample"))
    off = pd.DataFrame(_eval_rows("ours", "run2", [6, 6, 8], pairs=(4.0, 4.0)) + _eval_rows("ours", "run2", [5, 5, 6], decode="sample", pairs=(4.0, 4.0)))
    table = mask_switch_table(on, off)
    rows = table[table["instance_id"] != "all"].set_index("instance_id")
    assert rows["same_greedy"].tolist() == [1, 0, 1] and rows.loc["DDT900_num10", ["eta_on", "eta_off"]].tolist() == pytest.approx([0.7, 0.6])
    assert rows["removed_pairs_on"].tolist() == pytest.approx([2.0, 2.0, 2.0])
    total = table[table["instance_id"] == "all"].iloc[0]
    assert total["same_greedy"] == 2 and total["n_instances"] == 3 and total["eta_on"] == pytest.approx(0.7)
    assert total["sampled_on"] == pytest.approx(0.6) and total["sampled_off"] == pytest.approx(16 / 30)


def _verify_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_policies", ROOT / "tools" / "verify_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_policy_check_compares_recorded_and_new_episodes():
    """tools/verify_policies.py: episodes are matched on instance, decoding and episode number."""
    module = _verify_module()
    recorded = pd.DataFrame(_eval_rows("ours", "run2", [6, 7, 8]) + _eval_rows("ours", "run2", [5, 6, 7], decode="sample"))
    new = pd.DataFrame(_eval_rows("ours", "run2", [6, 7, 9]))                    # greedy only, one episode differs
    new.loc[1, "decision_count"] = 21
    table = module.compare("ours", "run2", recorded, new)
    assert len(table) == 3 and set(table["decode"]) == {"greedy"}                # sampled episodes were not repeated
    rows = table.set_index("instance_id")
    assert rows["same_orders"].tolist() == [False, True, True]                   # sorted by instance id: DDT1600 first
    assert rows.loc["DDT900_num10", "same_decisions"] == False and rows.loc["DDT500_num10", "same_decisions"] == True  # noqa: E712
    assert rows.loc["DDT1600_num10", ["completed_recorded", "completed_new"]].tolist() == [8, 9]
    assert module.policy_file(ROOT / "result" / "no_such_method" / "run1") is None
    assert "ours" in module.default_methods()


def test_policy_check_labels_rows_with_the_versions_of_their_records(tmp_path):
    """The versions of a check are those written with its new records, not those of the machine that reads them."""
    module = _verify_module()
    out = tmp_path / "ours" / "run2" / "eval_results.csv"
    out.parent.mkdir(parents=True)
    assert module.read_versions(out) == {"python": "", "torch": ""}                  # records without a versions file
    (out.parent / module.VERSIONS).write_text("python: 3.10.20\ntorch: 2.1.2+cpu\n", encoding="utf-8")
    assert module.read_versions(out) == {"python": "3.10.20", "torch": "2.1.2+cpu"}
    module.write_versions(out)                                                       # what an evaluation writes
    assert module.read_versions(out) == module.current_versions()


def test_recorded_policy_check_covers_every_run_that_holds_a_policy():
    """result/seeds/policy_check.csv: one block per run with a policy file, every instance of the run's recorded
    evaluation in it, every greedy episode with the recorded counts, and the versions of each block equal to the
    versions file written with the block's records."""
    module = _verify_module()
    check = pd.read_csv(ROOT / "result" / "seeds" / "policy_check.csv", dtype={"python": str, "torch": str})
    inventory = pd.read_csv(ROOT / "result" / "seeds" / "runs.csv")
    with_policy = {(m, r) for m, r, has in zip(inventory["method"], inventory["run_id"], inventory["policy_file"]) if has}
    assert with_policy and set(zip(check["method"], check["run_id"])) == with_policy
    assert bool(check["same_orders"].all()) and bool(check["same_decisions"].all())
    for (method, run), block in check.groupby(["method", "run_id"]):
        recorded = pd.read_csv(ROOT / "result" / method / run / "eval_results.csv", low_memory=False)
        greedy = recorded[recorded["decode"] == "greedy"]
        assert sorted(block["instance_id"]) == sorted(greedy["instance_id"]), (method, run)
        versions = module.read_versions(ROOT / "result" / "seeds" / "policy_check" / method / run / "eval_results.csv")
        assert set(block["python"]) == {versions["python"]} and set(block["torch"]) == {versions["torch"]}, (method, run)
        assert versions["python"] and versions["torch"], (method, run)

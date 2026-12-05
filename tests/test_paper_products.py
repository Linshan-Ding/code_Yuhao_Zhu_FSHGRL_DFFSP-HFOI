"""The tables of the manuscript regenerate from the records of the repository: the edition of the base experiment
(one training run per method) byte for byte from result/, and the edition over the training runs of the seed
replication from result/seeds/eval_results.csv. The generators with several training runs are also checked on a
synthetic tree of runs with hand-computed values."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts", ROOT / "paper_assets" / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from result.aggregate import aggregate  # noqa: E402
from result.csvio import same_table  # noqa: E402
from tests.test_seeds import METHODS, S, _tree  # noqa: E402

BASE_TABLES = ROOT / "paper_assets" / "tables"
RUN_ENV = ("FSHGRL_EVAL_FILE", "FSHGRL_AGG_DIR", "FSHGRL_RUNS")


def _make_tables(monkeypatch, result: Path, tables: Path):
    """A fresh make_tables module that reads ``result`` and writes ``tables``."""
    sys.modules.pop("make_tables", None)
    module = importlib.import_module("make_tables")
    monkeypatch.setattr(module, "RESULT", result)
    monkeypatch.setattr(module, "TABLES", tables)
    return module


def _records(root: Path) -> Path:
    """Synthetic tree of runs whose merged records carry every column of an evaluation file."""
    eval_path = _tree(root)
    frame = pd.read_csv(eval_path)
    frame["gap"] = np.nan                                                # no reference solution in the synthetic tree
    frame.to_csv(eval_path, index=False)
    return eval_path


def _same_bytes(written: Path, committed: Path) -> list:
    """Names of the .tex files of ``written`` that differ from the file of the same name in ``committed``."""
    names = sorted(p.name for p in written.glob("*.tex"))
    assert names, "no table written"
    return [name for name in names if not (committed / name).exists()
            or (committed / name).read_bytes() != (written / name).read_bytes()]


@pytest.mark.skipif(not (ROOT / "result" / "eval_results.csv").exists(), reason="the records of the base experiment are absent")
def test_base_tables_regenerate_byte_for_byte(tmp_path, monkeypatch):
    for name in RUN_ENV:
        monkeypatch.delenv(name, raising=False)
    module = _make_tables(monkeypatch, ROOT / "result", tmp_path)
    module.main()
    assert len(list(tmp_path.glob("*.tex"))) >= 17
    assert _same_bytes(tmp_path, BASE_TABLES) == []


@pytest.mark.skipif(not (BASE_TABLES / "seeds" / "ablation.tex").exists()
                    or not (ROOT / "result" / "seeds" / "eval_results.csv").exists(),
                    reason="the records or the tables of the seed replication are absent")
def test_tables_over_the_training_runs_regenerate_byte_for_byte(tmp_path, monkeypatch):
    seeds = ROOT / "result" / "seeds"
    runs = sorted(pd.read_csv(seeds / "runs.csv")["run_id"].unique(), key=lambda r: int(r[3:]))
    written = aggregate(seeds / "eval_results.csv", tmp_path / "paper", runs=runs, runs_dir=ROOT / "result")
    for name in ("paired_tests", "ablation_results", "advantage_table", "friedman"):
        assert same_table(pd.read_csv(written[name]), pd.read_csv(seeds / "paper" / f"{name}.csv")), name
    paired = pd.read_csv(written["paired_tests"]).set_index("comparator")
    other = pd.read_csv(seeds / "seed_paired.csv").set_index("comparator").reindex(paired.index)
    for column in ("n", "wins", "ties", "losses", "r_plus", "r_minus", "p_value", "p_holm"):
        assert np.allclose(paired[column].astype(float), other[column].astype(float)), column
    assert np.allclose(paired["mean_delta"], other["delta_mean_pp"])
    monkeypatch.setenv("FSHGRL_EVAL_FILE", str(seeds / "eval_results.csv"))
    monkeypatch.setenv("FSHGRL_AGG_DIR", str(tmp_path / "paper"))
    monkeypatch.setenv("FSHGRL_RUNS", ",".join(r[3:] for r in runs))
    module = _make_tables(monkeypatch, ROOT / "result", tmp_path / "tables")
    module.main(["runs"])
    assert _same_bytes(tmp_path / "tables", BASE_TABLES / "seeds") == []
    assert not (tmp_path / "tables" / "sensitivity.tex").exists()          # not a table of the training runs


def test_tables_of_several_runs_hold_the_means_over_the_runs(tmp_path, monkeypatch):
    eval_path = _records(tmp_path)
    for log_path in tmp_path.glob("*/run*/log.csv"):                      # the trainer also logs the wall clock
        log = pd.read_csv(log_path)
        log["wall_time_s"] = 1800.0 * (log["epoch"] + 1)
        log.to_csv(log_path, index=False)
    paper = tmp_path / "seeds" / "paper"
    aggregate(eval_path, paper, runs=["run1", "run2", "run3"], runs_dir=tmp_path)
    monkeypatch.setenv("FSHGRL_EVAL_FILE", str(eval_path))
    monkeypatch.setenv("FSHGRL_AGG_DIR", str(paper))
    monkeypatch.setenv("FSHGRL_RUNS", "1,2,3")
    module = _make_tables(monkeypatch, tmp_path, tmp_path / "tables")
    module.main(["ablation", "wilcoxon", "comparison_pdr", "hyperparameters", "evaluation_statistics",
                 "training_statistics", "sampled_decoding"])
    ablation = (tmp_path / "tables" / "ablation.tex").read_text(encoding="utf-8")
    assert f"(500, {S}) & {(6 + 7 + 6) / 30:.4f} & {(5 + 5 + 4) / 30:.4f} & {(5 + 6 + 4) / 30:.4f} & {(4 + 4 + 5) / 30:.4f}" in ablation
    assert f"Mean & {66 / 90:.4f} & {48 / 90:.4f} & {56 / 90:.4f} & {43 / 90:.4f}" in ablation
    wilcoxon = pd.read_csv(tmp_path / "tables" / "wilcoxon.csv").set_index("comparator")
    assert wilcoxon.loc["nm", "mean_delta"] == pytest.approx((66 - 56) / 90 * 100)
    assert wilcoxon.loc["nm", ["wins", "ties", "losses"]].tolist() == [3, 0, 0]
    comparison = pd.read_csv(tmp_path / "tables" / "comparison_pdr.csv")
    assert comparison["ours_eta"].tolist() == pytest.approx([19 / 30, 22 / 30, 25 / 30])   # means over the three runs
    assert comparison["fifo_eta"].tolist() == pytest.approx([0.5, 0.6, 0.6])
    hyper = pd.read_csv(tmp_path / "tables" / "hyperparameters.csv").set_index("parameter")["value"]
    assert hyper["Decoding / independent runs $K$"].endswith("/ 3 (seeds 1, 2 and 3)")
    evaluation = pd.read_csv(tmp_path / "tables" / "evaluation_statistics.csv").set_index("quantity")["value"]
    assert evaluation["Training runs"] == "3" and evaluation["Instances (greedy episodes per run)"] == "3"
    assert evaluation["Pruned pairs (\\%)"] == "2.5" and evaluation["Pruned pairs per run (\\%)"] == "2.50 / 2.50 / 2.50"
    assert evaluation["Time per decision per run (ms)"] == "5.0 / 5.0 / 5.0"
    training = pd.read_csv(tmp_path / "tables" / "training_statistics.csv")
    assert list(training[training["method"] == "ours"]["run_id"]) == ["run1", "run2", "run3", "all"]
    pooled = training[(training["method"] == "ours") & (training["run_id"] == "all")].iloc[0]
    assert pooled["iterations"] == 12 and pooled["transitions_mean"] == 40 and pooled["wall_clock_h"] == 2.0
    assert pooled["best_val_iteration"] == "2 / 2 / 2" and pooled["pruned_pct_mean"] == 2.5
    sampled = pd.read_csv(tmp_path / "tables" / "sampled_decoding.csv")
    assert sampled["ours"].tolist() == pytest.approx([16 / 30, 19 / 30, 22 / 30])            # one order fewer per run
    assert set(METHODS) <= set(sampled.columns)

    for name in RUN_ENV:                                   # one run and no redirect: the columns of the base tables
        monkeypatch.delenv(name)
    single = _make_tables(monkeypatch, tmp_path, tmp_path / "single")
    single.main(["hyperparameters", "training_statistics"])
    base = pd.read_csv(tmp_path / "single" / "training_statistics.csv")
    assert "run_id" not in base.columns and len(base) == len(METHODS) and base["iterations"].tolist() == [4] * 4
    value = pd.read_csv(tmp_path / "single" / "hyperparameters.csv").set_index("parameter")["value"]
    assert "seeds" not in value["Decoding / independent runs $K$"]


def test_unknown_table_name_is_refused(tmp_path, monkeypatch):
    module = _make_tables(monkeypatch, tmp_path, tmp_path / "tables")
    with pytest.raises(SystemExit):
        module.main(["no_such_table"])
    assert set(module.RUN_TABLES) <= set(module.TABLE_WRITERS)


def test_aggregate_reads_the_curves_from_the_runs_folder(tmp_path):
    eval_path = _records(tmp_path / "runs")
    for run_dir in (tmp_path / "runs").glob("*/run*"):
        pd.DataFrame({"epoch": [0, 10], "instance_id": "VAL0", "obj": [0.6, 0.5],
                      "fulfillment_rate": [0.4, 0.5]}).to_csv(run_dir / "val_curve.csv", index=False)
    before = sorted(p.relative_to(tmp_path) for p in (tmp_path / "runs").rglob("*"))
    written = aggregate(eval_path, tmp_path / "out", runs=["run1", "run2"], runs_dir=tmp_path / "runs")
    conv = pd.read_csv(written["conv_ours"])
    assert conv["mean"].tolist() == pytest.approx([0.6, 0.5]) and (tmp_path / "out" / "conv_nf.csv").exists()
    assert sorted(p.relative_to(tmp_path) for p in (tmp_path / "runs").rglob("*")) == before   # nothing written there
    assert not any(name.startswith("conv_") for name in aggregate(eval_path, tmp_path / "out2"))  # no run folders in out_dir

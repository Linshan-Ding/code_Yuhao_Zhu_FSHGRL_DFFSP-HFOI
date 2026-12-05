"""Tables and figures of the manuscript on the basis of every training run (three seeds per learned method).

The generators of the base experiment (result/aggregate.py, paper_assets/scripts/make_tables.py and the figure
scripts) are run on the merged records of the runs, result/seeds/eval_results.csv (run_12). Every cell of a table
is then the mean over the training runs of a method, the paired tests compare the per-configuration means over the
runs, Table 6 states the number of runs and the training statistics list every run. The paired tests and the
Friedman ranks must equal those of result/seeds/ (run_13); a difference stops the script.
Products, in folders of their own: result/seeds/paper/ (aggregates), paper_assets/tables/seeds/ and
paper_assets/figures/generated/seeds/. The products of the base experiment (result/*.csv, paper_assets/tables/*.tex,
paper_assets/figures/generated/*) are not touched, and neither are the files of result/seeds/.
Tables that do not depend on the training run (instance statistics, generator settings) and the threshold
sensitivity of the base policy are not repeated here.

Argument, optional: ``--smoke`` works on result/smoke/."""
import os
import sys
import time

import pandas as pd
from _bootstrap import ROOT, base_runs, done, replication_cfg, run_py, smoke_mode, step

SMOKE = smoke_mode()
CFG = replication_cfg()
RESULT = ROOT / "result" / "smoke" if SMOKE else ROOT / "result"
SEEDS = RESULT / "seeds"
PAPER = SEEDS / "paper"                                             # aggregates of the merged records
TABLES = RESULT / "tables" / "seeds" if SMOKE else ROOT / "paper_assets" / "tables" / "seeds"
FIGURES = RESULT / "figures" / "seeds" if SMOKE else ROOT / "paper_assets" / "figures" / "generated" / "seeds"
METHODS = ["ours", "nm"] if SMOKE else CFG["methods"]
RUNS = [1, 2] if SMOKE else sorted({k for m in METHODS for k in base_runs(m)} | set(CFG["runs"]))
RUN_NAMES = [f"run{k}" for k in RUNS]
FIGURE_SCRIPTS = ["paper_assets/figures/src/fig_train_curve.py", "paper_assets/figures/src/fig_ablation_paired_gains.py",
                  "paper_assets/figures/src/fig_decision_time.py"]
PAIRED_COLUMNS = ["n", "wins", "ties", "losses", "r_plus", "r_minus", "p_value", "p_holm"]


def require_complete_inventory() -> None:
    """Every run of the matrix must be trained and evaluated (result/seeds/runs.csv of run_13)."""
    path = SEEDS / "runs.csv"
    if not (SEEDS / "eval_results.csv").exists() or not path.exists():
        sys.exit(f"[FAIL] {SEEDS / 'eval_results.csv'} or {path} missing: run scripts/run_12_eval_seeds.py and "
                 "scripts/run_13_aggregate_seeds.py first")
    runs = pd.read_csv(path)
    runs = runs[runs["method"].isin(METHODS) & runs["run_id"].isin(RUN_NAMES)]
    open_runs = runs[~(runs["complete"].astype(bool) & runs["evaluated"].astype(bool))]
    if len(runs) != len(METHODS) * len(RUN_NAMES) or not open_runs.empty:
        names = ", ".join(f"{r.method}/{r.run_id}" for r in open_runs.itertuples()) or "rows missing from runs.csv"
        sys.exit(f"[FAIL] the tables of the manuscript need every run of {len(METHODS)} methods x runs {RUNS}; "
                 f"not trained or not evaluated: {names}")


def same_tests() -> None:
    """The paired tests and the Friedman ranks computed here equal those of result/seeds/ (run_13)."""
    mine = pd.read_csv(PAPER / "paired_tests.csv").set_index("comparator")
    theirs = pd.read_csv(SEEDS / "seed_paired.csv").set_index("comparator").reindex(mine.index)
    for column in PAIRED_COLUMNS:
        if not (mine[column].astype(float) - theirs[column].astype(float)).abs().max() < 1e-9:
            sys.exit(f"[FAIL] column {column} of {PAPER / 'paired_tests.csv'} differs from seed_paired.csv")
    if not (mine["mean_delta"] - theirs["delta_mean_pp"]).abs().max() < 1e-9:
        sys.exit("[FAIL] the mean differences differ from seed_paired.csv")
    if (PAPER / "friedman.csv").exists() and (SEEDS / "seed_friedman.csv").exists():
        ranks = pd.read_csv(PAPER / "friedman.csv").set_index("method")["mean_rank"]
        other = pd.read_csv(SEEDS / "seed_friedman.csv").set_index("method")["mean_rank"].reindex(ranks.index)
        if not (ranks - other).abs().max() < 1e-9:
            sys.exit("[FAIL] the Friedman ranks differ from seed_friedman.csv")
    print(f"       paired tests and Friedman ranks equal those of {SEEDS.relative_to(ROOT)}/", flush=True)


t0 = time.time()
require_complete_inventory()
step(f"manuscript tables and figures over runs {RUNS} of {len(METHODS)} methods: aggregates")
run_py("result.aggregate", "--eval", (SEEDS / "eval_results.csv").relative_to(ROOT), "--out-dir", PAPER.relative_to(ROOT),
       "--runs-dir", RESULT.relative_to(ROOT), "--runs", *RUN_NAMES)
same_tests()
ENV = dict(os.environ, FSHGRL_RESULT_DIR=str(RESULT), FSHGRL_EVAL_FILE=str(SEEDS / "eval_results.csv"),
           FSHGRL_AGG_DIR=str(PAPER), FSHGRL_RUNS=",".join(str(k) for k in RUNS), FSHGRL_TABLE_DIR=str(TABLES),
           FSHGRL_FIG_DIR=str(FIGURES))
step("figures")
for script in FIGURE_SCRIPTS:
    run_py(script, env=ENV)
step("LaTeX tables")
run_py("paper_assets/scripts/make_tables.py", "runs", env=ENV)        # the tables that depend on the training runs
done(t0, PAPER / "paired_tests.csv", PAPER / "ablation_results.csv", PAPER / "friedman.csv", TABLES / "ablation.tex",
     TABLES / "wilcoxon.tex", TABLES / "comparison_pdr_grouped.tex", TABLES / "comparison_drl_grouped.tex",
     TABLES / "hyperparameters.tex", TABLES / "training_statistics.csv", FIGURES / "train_curve.pdf",
     FIGURES / "ablation_paired_gains.pdf", FIGURES / "decision_time_configurations.pdf")

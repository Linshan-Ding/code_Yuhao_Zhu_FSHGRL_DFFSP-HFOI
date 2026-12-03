"""Seed replication, step 3: statistics, tables and figures over the training runs of every learned method.

Reads result/seeds/eval_results.csv (run_12) and the training logs of result/<method>/run<k>/ and writes
(result/seeds.py): result/seeds/runs.csv (inventory of the runs; a wrong seed or a configuration that differs
from run 1 aborts), integer_check.csv, seed_summary.csv (run means, mean and standard deviation over the runs per
tier), seed_per_instance.csv, seed_paired.csv (FSHGRL against every comparator: per run, over all pairings of
runs, and the paired Wilcoxon test on the per-configuration means over the runs), seed_friedman.csv,
seed_factorial.csv (the 2 x 2 design of the fluid guidance), seed_training_window.csv / seed_training_paired.csv /
seed_training_curve.csv (greedy fulfilment on the pool instance of every iteration, a readout that does not depend
on the choice of a checkpoint) and seed_mask_stats.csv (activity of the fluid mask per run).
Tables: paper_assets/tables/seed_*.tex (paper_assets/scripts/make_seed_tables.py); figures:
paper_assets/figures/generated/seed_replication, seed_training_fluid, seed_training_methods.
The products of the base experiment (result/*.csv, the other tables and figures) are not touched. Runs that are
not available yet are reported and the tables use the runs that exist, so the script can be started at any time.

Argument, optional: ``--smoke`` works on result/smoke/."""
import os
import time

from _bootstrap import ROOT, base_runs, done, replication_cfg, run_py, smoke_mode, step

SMOKE = smoke_mode()
CFG = replication_cfg()
FIGURE_SCRIPTS = ["paper_assets/figures/src/fig_seed_replication.py", "paper_assets/figures/src/fig_seed_training.py"]
RESULT = ROOT / "result" / "smoke" if SMOKE else ROOT / "result"
METHODS = ["ours", "nm"] if SMOKE else CFG["methods"]
RUNS = [1, 2] if SMOKE else sorted({k for m in METHODS for k in base_runs(m)} | set(CFG["runs"]))
WINDOW = [0, 2] if SMOKE else CFG["curve_window"]                  # the smoke runs have two iterations
ENV = (dict(os.environ, FSHGRL_RESULT_DIR=str(RESULT), FSHGRL_FIG_DIR=str(RESULT / "figures"),
            FSHGRL_TABLE_DIR=str(RESULT / "tables")) if SMOKE else None)
TABLES = RESULT / "tables" if SMOKE else ROOT / "paper_assets" / "tables"
FIGURES = RESULT / "figures" if SMOKE else ROOT / "paper_assets" / "figures" / "generated"

t0 = time.time()
step(f"seed replication: statistics over runs {RUNS} of {len(METHODS)} methods (window {WINDOW})")
run_py("result.seeds", "--result-dir", RESULT.relative_to(ROOT), "--methods", *METHODS, "--runs", *RUNS,
       "--window", *WINDOW)
step("seed replication: figures")
for script in FIGURE_SCRIPTS:
    run_py(script, env=ENV)
step("seed replication: LaTeX tables")
run_py("paper_assets/scripts/make_seed_tables.py", env=ENV)
done(t0, RESULT / "seeds" / "runs.csv", RESULT / "seeds" / "seed_summary.csv", RESULT / "seeds" / "seed_paired.csv",
     RESULT / "seeds" / "seed_factorial.csv", RESULT / "seeds" / "seed_training_window.csv",
     RESULT / "seeds" / "seed_mask_stats.csv", TABLES / "seed_replication.tex", TABLES / "seed_factorial.tex",
     FIGURES / "seed_replication.pdf", FIGURES / "seed_training_fluid.pdf")

"""Evaluate every trained run of the base experiment and build result/eval_results.csv.

Generalization paradigm: for each result/<method>/run<k>/ of the base experiment (k = 1 .. N of configs/runs.yaml)
the checkpoint named in configs/runs.yaml (eval.checkpoint; auto = best_val_checkpoint.pt) is evaluated on every
instance of the configured evaluation tiers (instance.eval_tiers) with greedy decoding plus eval.sampled_episodes
sampled episodes.
Per-instance paradigm: each result/<method>/<instance_id>/run<k>/ checkpoint (auto = best_greedy_checkpoint.pt)
is evaluated on its own instance. One eval_results.csv per run, merged afterwards together with the rule rows
of result/rules.csv; the training incumbents (fixed_set_final.csv) are collected into result/incumbents.csv.

A run whose eval_results.csv exists is not evaluated again and its recorded rows are merged as they are, with or
without its checkpoint (checkpoints are not part of the repository); a run whose training has not finished is
left out. The additional runs of the seed replication (scripts/run_11 to run_13) are not merged here:
result/eval_results.csv holds the base experiment only."""
import sys
import time

from _bootstrap import (METHOD_CONFIGS, ROOT, base_runs, done, eval_job, eval_settings, eval_tiers_cfg, merge_csv,
                        paradigm, plan_evaluations, resolve_workers, run_complete, run_jobs, run_py, step)

PARALLEL, RESOURCE, MAX_CONCURRENT, GPU_MEM_PER_JOB_GB = True, "cpu", 3, None
METHODS = list(METHOD_CONFIGS)          # ours, nfe, nm, nf, ng, na, hsddqn, hgnn_ppo, a2c, dqn, ddqn
GENERALIZATION = paradigm() == "generalization"
SETTINGS = eval_settings(GENERALIZATION)
CHECKPOINT, EPISODES, BATCH = SETTINGS["checkpoint"], SETTINGS["episodes"], SETTINGS["batch"]
TIERS = SETTINGS["tiers"]               # None: each run's snapshot names its evaluation tiers
MERGED = ROOT / "result" / "eval_results.csv"


def run_dirs(method: str) -> list:
    """Run directories of the base experiment of ``method`` that exist, in a fixed order."""
    root, names = ROOT / "result" / method, [f"run{k}" for k in base_runs(method)]
    if GENERALIZATION:
        return [root / name for name in names if (root / name).is_dir()]
    return sorted(p for p in root.glob("*/run*") if p.is_dir() and p.name in names)


t0 = time.time()
jobs, parts, absent, unfinished = [], [], [], []
for method in METHODS:
    dirs = run_dirs(method)
    recorded, pending, missing = plan_evaluations(dirs, CHECKPOINT)
    absent += missing
    for run_dir in dirs:
        if run_dir in missing:
            continue
        if run_dir in pending and not run_complete(run_dir):       # a checkpoint of a run that is still training
            unfinished.append(run_dir)
            continue
        parts.append(run_dir / "eval_results.csv")
        if run_dir in pending:
            jobs.append(eval_job(method, run_dir, CHECKPOINT, EPISODES, BATCH,
                                 tiers=TIERS if GENERALIZATION else None))
for run_dir in absent:
    print(f"[WARN] {run_dir.relative_to(ROOT)}: neither eval_results.csv nor {CHECKPOINT}; the run is left out",
          flush=True)
for run_dir in unfinished:
    print(f"[WARN] {run_dir.relative_to(ROOT)}: training not finished (train_meta.yaml); the run is left out",
          flush=True)
if not parts:
    sys.exit("[FAIL] no trained runs with the expected checkpoint under result/<method>/: run scripts 03-05 first")
what = (f"tiers {TIERS}" if TIERS else f"each run's snapshot tiers (default {eval_tiers_cfg()})") if GENERALIZATION else "own instance"
step(f"evaluate {len(jobs)} checkpoint(s) ({CHECKPOINT}; {what}; greedy + {EPISODES} sampled episodes each); "
     f"{len(parts) - len(jobs)} recorded evaluation(s) kept")
if jobs:
    run_jobs(jobs, resolve_workers(MAX_CONCURRENT, RESOURCE, GPU_MEM_PER_JOB_GB, parallel=PARALLEL))

step("merge evaluation rows with the rule results; collect training incumbents")
rules = ROOT / "result" / "rules.csv"
if not rules.exists():
    print("[WARN] result/rules.csv missing (run scripts/run_06_run_rules.py); eval_results.csv has no rule rows")
merge_csv(parts + [rules], MERGED)
incumbent_parts = []
for method in METHODS:
    out = ROOT / "result" / f"{method}_incumbents.csv"
    written = False
    for k in base_runs(method):
        pattern = f"run{k}/fixed_set_final.csv" if GENERALIZATION else f"*/run{k}/fixed_set_final.csv"
        if list((ROOT / "result" / method).glob(pattern)):
            run_py("eval.py", "--collect", f"result/{method}/{pattern}", "--method", method, "--out",
                   out.relative_to(ROOT), *(["--append"] if written else []))
            written = True
    if written:
        incumbent_parts.append(out)
merge_csv(incumbent_parts, ROOT / "result" / "incumbents.csv")
done(t0, MERGED, ROOT / "result" / "incumbents.csv")

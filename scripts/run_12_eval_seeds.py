"""Seed replication, step 2: evaluate the additional runs and merge the evaluation records of every run.

For each method of configs/runs.yaml replication.methods and each run of replication.runs, the validation-selected
checkpoint result/<method>/run<k>/best_val_checkpoint.pt is evaluated under the protocol of the base experiment
(scripts/run_07_eval_main.py: the evaluation tiers of the run's snapshot, one greedy episode and
eval.sampled_episodes sampled episodes per instance, one CPU thread) -> result/<method>/run<k>/eval_results.csv.
A recorded evaluation is kept and not repeated, so run 1 enters with the records of the base experiment and needs
no checkpoint. The evaluated policy of every run with a checkpoint is exported as result/<method>/run<k>/policy.pt
(weights and configuration without the optimiser state; tracked by git, tools/export_policy.py).

Product: result/seeds/eval_results.csv, the rows of runs 1 .. K of the eight methods followed by the rule rows of
result/rules.csv. result/eval_results.csv (the base experiment) is not modified. Runs that are still training or
absent are listed and left out, so the script can be used on every machine of a split launch (run_11 --part)
and again after the run folders have been collected on one machine.

Arguments, all optional: an integer caps the concurrent evaluations; ``--smoke`` works on result/smoke/."""
import sys
import time

from _bootstrap import (ROOT, base_runs, done, eval_job, eval_settings, merge_csv, plan_evaluations, read_yaml,
                        replication_cfg, resolve_workers, run_complete, run_jobs, run_py, smoke_mode, step)

PARALLEL, RESOURCE, MAX_CONCURRENT, GPU_MEM_PER_JOB_GB = True, "cpu", 3, None
SMOKE = smoke_mode()
SMOKE_METHODS, SMOKE_RUNS = ["ours", "nm"], [1, 2]
CFG = replication_cfg()
METHODS = SMOKE_METHODS if SMOKE else CFG["methods"]
RESULT = ROOT / "result" / "smoke" if SMOKE else ROOT / "result"
SETTINGS = eval_settings(generalization=True)
CHECKPOINT, BATCH, TIERS = SETTINGS["checkpoint"], SETTINGS["batch"], SETTINGS["tiers"]
EPISODES = 2 if SMOKE else SETTINGS["episodes"]
INSTANCES = ([name.replace(".txt", "") for name in read_yaml(ROOT / "configs" / "smoke.yaml")["instance"]["val_instances"]]
             if SMOKE else None)             # smoke: the two validation instances only
MERGED = RESULT / "seeds" / "eval_results.csv"


def all_runs(method: str) -> list:
    """Run indices of ``method`` in the replication: the base runs followed by the additional ones."""
    return SMOKE_RUNS if SMOKE else sorted(set(base_runs(method)) | set(CFG["runs"]))


t0 = time.time()
jobs, parts, exports, waiting = [], [], [], []
for method in METHODS:
    dirs = [RESULT / method / f"run{k}" for k in all_runs(method)]
    finished = [d for d in dirs if run_complete(d)]
    waiting += [d for d in dirs if d not in finished]
    recorded, pending, missing = plan_evaluations(finished, CHECKPOINT)
    waiting += missing
    for run_dir in finished:
        if run_dir in missing:
            continue
        parts.append(run_dir / "eval_results.csv")
        if (run_dir / CHECKPOINT).exists() and not (run_dir / "policy.pt").exists():
            exports.append(run_dir)
        if run_dir in pending:
            jobs.append(eval_job(method, run_dir, CHECKPOINT, EPISODES, BATCH,
                                 tiers=None if SMOKE else TIERS, instances=INSTANCES))
for run_dir in waiting:
    state = "trained, but neither eval_results.csv nor the checkpoint is here" if run_complete(run_dir) else \
        ("training not finished" if run_dir.exists() else "not trained on this machine")
    print(f"[WAIT] {run_dir.relative_to(ROOT)}: {state}", flush=True)
if not parts:
    sys.exit("[FAIL] no finished run of the replication methods under result/<method>/: train them first "
             "(scripts 03-05 for run 1, scripts/run_11_train_seeds.py for the additional runs)")

step(f"seed replication: evaluate {len(jobs)} checkpoint(s) ({CHECKPOINT}; greedy + {EPISODES} sampled episodes); "
     f"{len(parts) - len(jobs)} recorded evaluation(s) kept; {len(waiting)} run(s) not available")
if jobs:
    run_jobs(jobs, resolve_workers(MAX_CONCURRENT, RESOURCE, GPU_MEM_PER_JOB_GB, parallel=PARALLEL))
if exports:
    step(f"export the evaluated policy of {len(exports)} run(s) as policy.pt")
    run_py("tools/export_policy.py", *[d.relative_to(ROOT) for d in exports])

step("merge the evaluation records of every run with the rule rows")
rules = RESULT / "rules.csv"
if not rules.exists():
    print(f"[WARN] {rules.relative_to(ROOT)} missing (scripts/run_06_run_rules.py): no rule rows in the merged file")
merge_csv(parts + [rules], MERGED)
print(f"[SEEDS] {len(parts)} run(s) merged" + (f"; {len(waiting)} run(s) still missing" if waiting else
                                               "; every run of the replication is in"), flush=True)
done(t0, MERGED)

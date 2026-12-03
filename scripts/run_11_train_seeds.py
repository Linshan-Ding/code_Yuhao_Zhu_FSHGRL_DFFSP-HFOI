"""Seed replication, step 1: train the additional runs of every learned method of the manuscript.

The base experiment trains each method once (run 1, seed 1; scripts run_03 to run_05). This script trains the
runs named in configs/runs.yaml (replication.runs: 2 and 3) for the methods of replication.methods (FSHGRL,
its five variants and the two learned comparators): 16 jobs. Run k uses seed k and exactly the configuration
of run 1, so the runs of a method differ in the seed alone; before any job starts, the effective configuration
of every method is compared with the one recorded for its run 1 and a difference stops the script.
Products: result/<method>/run<k>/ with the files of a base run (train_metrics.csv, curve.csv, val_curve.csv,
log.csv, config_snapshot.yaml, train_meta.yaml and the checkpoints). Nothing of run 1 is touched.

Arguments, all optional: an integer caps the concurrent jobs; ``--part i/n`` makes this machine take jobs
i, i + n, i + 2n, ... of the matrix (three machines: --part 1/3, --part 2/3 and --part 3/3); ``--list`` prints
the jobs of this machine with their state and starts nothing; ``--smoke`` trains a two-iteration matrix (two
methods, runs 1 and 2) under result/smoke/ to check the chain (run_00_smoke.py).
Finished runs are skipped, interrupted runs resume from last_checkpoint.pt, so the command can be repeated."""
import sys

from _bootstrap import (CONFIGS, METHOD_CONFIGS, ROOT, machine_part, paradigm, read_yaml, replication_cfg,
                        replication_jobs, require_train_confirmed, resolve_workers, run_complete, run_jobs, smoke_mode,
                        step, take_part)

PARALLEL, RESOURCE, MAX_CONCURRENT, GPU_MEM_PER_JOB_GB = True, "cpu", 2, None
SMOKE = smoke_mode()
SMOKE_METHODS, SMOKE_RUNS = ["ours", "nm"], [1, 2]
CFG = replication_cfg()
METHODS = SMOKE_METHODS if SMOKE else CFG["methods"]
RUNS = SMOKE_RUNS if SMOKE else CFG["runs"]
PREFIX = "smoke/" if SMOKE else ""


def configuration_drift(method: str) -> dict:
    """Differences between the configuration recorded for run 1 of ``method`` and the one a new run would get."""
    snapshot = read_yaml(ROOT / "result" / method / "run1" / "config_snapshot.yaml")
    if not snapshot.get("train_paras"):
        return {}
    from result.seeds import config_diff
    from train import load_config

    current = load_config([ROOT / name for name in CONFIGS + METHOD_CONFIGS[method]])["train_paras"]
    return config_diff(snapshot["train_paras"], dict(current))


unknown = [m for m in METHODS if m not in METHOD_CONFIGS]
if unknown:
    sys.exit(f"[FAIL] configs/runs.yaml replication.methods names unknown methods: {unknown}")
if paradigm() != "generalization":
    sys.exit("[FAIL] the seed replication needs instance.paradigm: generalization (configs/instance.yaml)")
if not SMOKE:
    require_train_confirmed()
    for method in METHODS:
        if not run_complete(ROOT / "result" / method / "run1"):
            print(f"[WARN] result/{method}/run1 is not a finished run: train the base experiment (scripts 03-05) "
                  "as well, the replication statistics need run 1", flush=True)
        drift = configuration_drift(method)
        if drift:
            lines = "\n".join(f"    {key}: run 1 has {old!r}, the configuration now gives {new!r}"
                              for key, (old, new) in drift.items())
            sys.exit(f"[FAIL] the configuration of {method} differs from the one recorded for its run 1; the "
                     f"additional runs would not be a seed replication:\n{lines}")

matrix = replication_jobs(METHODS, RUNS, prefix=PREFIX, overlays=["configs/smoke.yaml"] if SMOKE else [],
                          extra_args=["--smoke"] if SMOKE else [])     # the 2 x 2 fluid design first
part = machine_part()
jobs = take_part(matrix, part)
step(f"seed replication: {len(METHODS)} methods x runs {RUNS} = {len(matrix)} training jobs"
     + (f"; part {part[0]}/{part[1]}: {len(jobs)} jobs on this machine" if part[1] > 1 else "")
     + (" (smoke)" if SMOKE else ""))
for job in jobs:
    run_dir = ROOT / "result" / job.name
    state = "finished" if job.finished() else ("to resume" if (run_dir / "last_checkpoint.pt").exists() else "to train")
    print(f"       {job.name:<22} seed {job.cmd[job.cmd.index('--seed') + 1]}   {state}", flush=True)
if "--list" in sys.argv[1:]:
    sys.exit(0)
run_jobs(jobs, resolve_workers(MAX_CONCURRENT, RESOURCE, GPU_MEM_PER_JOB_GB, parallel=PARALLEL))

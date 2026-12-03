"""Train the proposed method (FSHGRL: PPO + fluid features + fluid candidate mask + sparse HGNN policy).
Generalization paradigm (the base configuration): N runs on the training pool (one pool instance per iteration),
validation on the two benchmark validation instances every val_every iterations, products
result/ours/run<k>/{train_metrics.csv,curve.csv,val_curve.csv,log.csv,best_val_checkpoint.pt,
best_greedy_checkpoint.pt,last_checkpoint.pt,config_snapshot.yaml,train_meta.yaml}. The method id and its
configuration overlays come from the registry of scripts/_bootstrap.py (OURS).
Per-instance paradigm (legacy): every benchmark instance x N runs -> result/ours/<instance_id>/run<k>/.
N = ours in configs/runs.yaml (1); run k uses seed k, recorded in its snapshot. Interrupted runs resume from
last_checkpoint.pt; finished runs (train_meta.yaml with a regular stop reason) are skipped. The additional
seeds of the seed replication are trained by scripts/run_11_train_seeds.py."""
from _bootstrap import (OURS, instance_ids, method_jobs, n_runs, paradigm, require_train_confirmed, resolve_workers,
                        run_jobs, step)

PARALLEL, RESOURCE, MAX_CONCURRENT, GPU_MEM_PER_JOB_GB = True, "cpu", 2, None
POOLS = OURS
TIERS = ("benchmark",)
N_RUNS = n_runs("ours", 1)

require_train_confirmed()
jobs = []
for tag, extra in (POOLS.items() if paradigm() == "generalization" else [("ours", [])]):
    jobs += method_jobs(tag, extra, instance_ids(*TIERS), N_RUNS)
step(f"train ours ({paradigm()}): {len(jobs)} jobs ({N_RUNS} runs per pool)")
run_jobs(jobs, resolve_workers(MAX_CONCURRENT, RESOURCE, GPU_MEM_PER_JOB_GB, parallel=PARALLEL))

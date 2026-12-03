"""Optional diagnostic of the seed replication: the fluid mask switched off at evaluation time on the test
configurations. It is not a step of the replication (run_11 to run_13) and run_all_seeds.py does not start it.

For every FSHGRL run that holds its selected policy (result/ours/run<k>/best_val_checkpoint.pt, else the exported
policy.pt) the policy is evaluated on the benchmark tier with the mask off (configs/sensitivity/eps_off.yaml on
top of the configuration of the paper; the policy is not retrained), one greedy episode and
eval.sampled_episodes sampled episodes per configuration, one CPU thread
-> result/seeds/mask_switch/run<k>/eval_results.csv. The evaluation with the mask on is the run's own
eval_results.csv (run_12). Products: result/seeds/mask_switch.csv (per run and configuration: greedy fulfilment
and number of decisions with the mask on and off, whether the two greedy episodes agree, the sampled means and
the pairs removed by the mask; result/seeds.py mask_switch_table) and paper_assets/tables/seed_mask_switch.tex.
The mask-threshold sensitivity of the manuscript (run_10) asks the same question on the twelve small instances,
where the mask removes a pair in few episodes; the benchmark configurations are where it is active.

Arguments, all optional: an integer caps the concurrent evaluations; ``--smoke`` works on result/smoke/."""
import os
import sys
import time

import pandas as pd

from _bootstrap import (ROOT, base_runs, done, eval_job, eval_settings, read_yaml, replication_cfg, resolve_workers,
                        run_complete, run_jobs, run_py, smoke_mode, step)

from result.csvio import write_csv_stable  # noqa: E402  (the project root is on sys.path after _bootstrap)
from result.seeds import mask_switch_table  # noqa: E402

PARALLEL, RESOURCE, MAX_CONCURRENT, GPU_MEM_PER_JOB_GB = True, "cpu", 3, None
SMOKE = smoke_mode()
METHOD, TIER, OVERLAY = "ours", "benchmark", "configs/sensitivity/eps_off.yaml"
RESULT = ROOT / "result" / "smoke" if SMOKE else ROOT / "result"
SETTINGS = eval_settings(generalization=True)
EPISODES = 2 if SMOKE else SETTINGS["episodes"]
RUNS = [1, 2] if SMOKE else sorted(set(base_runs(METHOD)) | set(replication_cfg()["runs"]))
INSTANCES = ([name.replace(".txt", "") for name in read_yaml(ROOT / "configs" / "smoke.yaml")["instance"]["val_instances"]]
             if SMOKE else None)
OVERLAYS = (["configs/smoke.yaml"] if SMOKE else []) + [OVERLAY]
OUT_DIR = RESULT / "seeds" / "mask_switch"
MERGED = RESULT / "seeds" / "mask_switch.csv"

t0 = time.time()
jobs, pairs = [], []
for k in RUNS:
    run_dir = RESULT / METHOD / f"run{k}"
    source = next((name for name in (SETTINGS["checkpoint"], "policy.pt") if (run_dir / name).exists()), None)
    regular = run_dir / "eval_results.csv"
    out = OUT_DIR / f"run{k}" / "eval_results.csv"
    if not run_complete(run_dir) or not regular.exists():
        print(f"[WAIT] {run_dir.relative_to(ROOT)}: not trained and evaluated yet (run_11, run_12)", flush=True)
        continue
    if source is None and not out.exists():
        print(f"[SKIP] {run_dir.relative_to(ROOT)}: neither {SETTINGS['checkpoint']} nor policy.pt is here, the "
              "policy cannot be evaluated again", flush=True)
        continue
    pairs.append((regular, out))
    if not out.exists():
        jobs.append(eval_job(METHOD, run_dir, source, EPISODES, SETTINGS["batch"],
                             tiers=None if SMOKE else [TIER], instances=INSTANCES, extra_configs=OVERLAYS, out=out,
                             label=f"{out.parent.relative_to(ROOT / 'result').as_posix()}", run_id=f"run{k}"))
if not pairs:
    sys.exit("[FAIL] no FSHGRL run with its policy and its regular evaluation: run scripts 11 and 12 first")
step(f"mask switch: {METHOD} runs {[p[1].parent.name for p in pairs]} on tier {TIER} with the mask off "
     f"(greedy + {EPISODES} sampled episodes); {len(pairs) - len(jobs)} recorded evaluation(s) kept")
if jobs:
    run_jobs(jobs, resolve_workers(MAX_CONCURRENT, RESOURCE, GPU_MEM_PER_JOB_GB, parallel=PARALLEL))

step("mask switch: compare with the regular evaluation (mask on)")
on = pd.concat([pd.read_csv(regular) for regular, _ in pairs], ignore_index=True)
off = pd.concat([pd.read_csv(out) for _, out in pairs], ignore_index=True)
on = on[on["instance_id"].isin(set(off["instance_id"]))]
write_csv_stable(mask_switch_table(on, off), MERGED)
ENV = (dict(os.environ, FSHGRL_RESULT_DIR=str(RESULT), FSHGRL_TABLE_DIR=str(RESULT / "tables")) if SMOKE else None)
run_py("paper_assets/scripts/make_seed_tables.py", env=ENV)
done(t0, MERGED, (RESULT / "tables" if SMOKE else ROOT / "paper_assets" / "tables") / "seed_mask_switch.tex")

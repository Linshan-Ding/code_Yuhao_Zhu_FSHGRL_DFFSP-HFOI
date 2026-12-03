"""Seed replication in one command: train the additional runs (run_11), evaluate them and merge the records of
every run (run_12), then write the statistics, tables and figures (run_13). The arguments are passed on: an
integer caps the concurrent jobs, ``--part i/n`` restricts the training to the jobs of one machine (the
evaluation and the statistics then cover the runs that this machine holds), ``--smoke`` checks the chain on
result/smoke/. Every step skips what is finished, so the command can be repeated after an interruption."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["run_11_train_seeds.py", "run_12_eval_seeds.py", "run_13_aggregate_seeds.py"]

t0 = time.time()
for script in STEPS:
    print("\n" + "#" * 72 + f"\n# seed replication: {script}\n" + "#" * 72, flush=True)
    if subprocess.call([sys.executable, str(HERE / script), *sys.argv[1:]]) != 0:
        sys.exit(f"[FAIL] {script} failed; later steps cancelled")
print(f"\n[ALL OK] seed replication data produced in {(time.time() - t0) / 60:.1f} min, see result/seeds/", flush=True)

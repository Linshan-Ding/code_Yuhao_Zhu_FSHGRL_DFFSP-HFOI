"""Export the validation-selected policy of training runs for the repository.

    python tools/export_policy.py result/ours/run2 result/ours/run3

For every run directory given, ``best_val_checkpoint.pt`` (trainer checkpoint with the optimiser state, not part
of the repository) is written as ``policy.pt``: the policy weights with the configuration and the iteration of
the checkpoint (agent/checkpoint.py ``export_policy``). ``policy.pt`` is tracked by git, so the evaluation of a
run can be repeated from the repository::

    python eval.py --ckpt result/ours/run2/policy.pt --decode both --method ours --run-id run2 --out result/check.csv

Runs without the checkpoint are reported and skipped; an existing ``policy.pt`` is kept.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from agent.checkpoint import POLICY_FILE, export_policy  # noqa: E402

CHECKPOINT = "best_val_checkpoint.pt"


def main() -> None:
    run_dirs = [Path(arg) for arg in sys.argv[1:]]
    if not run_dirs:
        raise SystemExit("usage: python tools/export_policy.py <run directory> [<run directory> ...]")
    for run_dir in run_dirs:
        run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
        target, source = run_dir / POLICY_FILE, run_dir / CHECKPOINT
        if target.exists():
            print(f"[SKIP] {target.relative_to(ROOT)} exists")
        elif not source.exists():
            print(f"[WARN] {source.relative_to(ROOT)} missing: no policy exported")
        else:
            export_policy(source, target)
            print(f"[POLICY] {target.relative_to(ROOT)} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

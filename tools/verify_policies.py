"""Check that an exported ``policy.pt`` of a run reproduces the greedy results recorded for that run.

    python tools/verify_policies.py                       # every run with a policy.pt, two validation instances
    python tools/verify_policies.py --methods ours ng     # a subset of methods
    python tools/verify_policies.py --runs 1 2 3          # more runs (runs of the seed replication)
    python tools/verify_policies.py --instances DDT500_num50 DDT1200_num100 DDT900_num50

The base experiment stored the evaluation of every run in ``result/<method>/run<k>/eval_results.csv``
(scripts/run_07_eval_main.py, scripts/run_12_eval_seeds.py) but the trainer checkpoints are not part of
the repository; ``policy.pt`` is the exported policy (tools/export_policy.py) that makes such an
evaluation repeatable. This tool re-evaluates the greedy episode of the given instances with the
exported policy and compares it with the recorded row: the fulfilment rate, the number of completed
orders and the number of decisions must all agree, otherwise the policy is not the one that was
evaluated and the run is reported as a failure (exit code 1).

The re-evaluation uses one CPU thread and the CPU device, as the recorded runs did.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["ours", "nfe", "nm", "nf", "ng", "na", "hsddqn", "hgnn_ppo"]        # the eight learned methods
DEFAULT_INSTANCES = ["DDT500_num50", "DDT1200_num100"]                         # the two validation instances
FIELDS = ("fulfillment_rate", "completed", "decision_count")


def recorded_rows(csv_path: Path, instances: list[str]) -> dict[str, dict]:
    """Greedy rows of the recorded evaluation, keyed by instance id."""
    out: dict[str, dict] = {}
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("decode") == "greedy" and row.get("instance_id") in instances:
                out[row["instance_id"]] = row
    return out


def evaluate(ckpt: Path, method: str, run_id: str, instances: list[str], out_csv: Path) -> dict[str, dict]:
    """Evaluate the greedy episode of ``instances`` with ``ckpt`` and return its rows keyed by instance."""
    cmd = [sys.executable, "eval.py", "--ckpt", str(ckpt), "--decode", "greedy",
           "--instances", *instances, "--method", method, "--run-id", run_id,
           "--threads", "1", "--device", "cpu", "--out", str(out_csv)]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "").strip()[-600:])
    rows: dict[str, dict] = {}
    with out_csv.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["instance_id"]] = row
    return rows


def close(want: str, got: str) -> bool:
    """Compare two recorded numbers; the fulfilment rate is compared at its 1e-9 precision."""
    try:
        a, b = float(want), float(got)
    except (TypeError, ValueError):
        return str(want).strip() == str(got).strip()
    return abs(a - b) <= 1e-9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="*", default=None, help=f"methods to check (default: all that have a policy), e.g. {METHODS}")
    ap.add_argument("--runs", nargs="*", type=int, default=[1], help="run indices to check (default: 1)")
    ap.add_argument("--instances", nargs="*", default=DEFAULT_INSTANCES, help="instances to re-evaluate")
    args = ap.parse_args()

    methods = args.methods or METHODS
    failures = 0
    checked = 0
    for method in methods:
        for run in args.runs:
            run_dir = ROOT / "result" / method / f"run{run}"
            ckpt = run_dir / "policy.pt"
            recorded_csv = run_dir / "eval_results.csv"
            if not ckpt.exists():
                print(f"[SKIP] {ckpt.relative_to(ROOT)} missing")
                continue
            if not recorded_csv.exists():
                print(f"[SKIP] {recorded_csv.relative_to(ROOT)} missing: nothing to compare against")
                continue
            want = recorded_rows(recorded_csv, args.instances)
            if not want:
                print(f"[SKIP] no recorded greedy row of {method}/run{run} on {args.instances}")
                continue

            with tempfile.TemporaryDirectory(prefix="verify-policies-") as tmp:
                try:
                    got = evaluate(ckpt, method, f"run{run}", sorted(want), Path(tmp) / "eval.csv")
                except RuntimeError as exc:
                    print(f"[FAIL] {method}/run{run}: evaluation failed: {exc}")
                    failures += 1
                    continue
            checked += 1
            for instance in sorted(want):
                row_got = got.get(instance)
                if row_got is None:
                    print(f"[FAIL] {method}/run{run} {instance}: no row produced")
                    failures += 1
                    continue
                diff = [f"{f}: recorded {want[instance][f]!r} got {row_got.get(f)!r}"
                        for f in FIELDS if not close(want[instance].get(f, ""), row_got.get(f, ""))]
                if diff:
                    print(f"[FAIL] {method}/run{run} {instance}: " + "; ".join(diff))
                    failures += 1
                else:
                    print(f"[OK  ] {method}/run{run} {instance}: eta {row_got['fulfillment_rate']}, "
                          f"completed {row_got['completed']}, decisions {row_got['decision_count']}")

    print(f"\n{checked} run(s) re-evaluated, {failures} mismatch(es)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

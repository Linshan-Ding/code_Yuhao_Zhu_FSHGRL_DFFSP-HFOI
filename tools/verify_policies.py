"""Re-evaluate the policies of the repository and compare the outcome with the recorded evaluation.

    python tools/verify_policies.py
    python tools/verify_policies.py --methods ours nm --runs 2 3 --tiers benchmark --jobs 2
    python tools/verify_policies.py --decode both --methods ours --runs 2
    python tools/verify_policies.py --methods ours --runs 1 --instances DDT500_num50 DDT1200_num100

The trainer checkpoints are not part of the repository; ``policy.pt`` is the exported policy of a run
(tools/export_policy.py) that makes its evaluation repeatable. For every run folder result/<method>/run<k>/ that
holds its selected policy (best_val_checkpoint.pt, else the exported policy.pt) the policy is run again on the
instances of the run's recorded evaluation (eval_results.csv): one greedy episode per instance on one CPU thread
and the CPU device, as the recorded runs did, and with ``--decode both`` the sampled episodes as well. The number
of on-time orders and the number of decisions of every episode are compared with the recorded ones; a policy
whose greedy episodes differ is not the policy that was evaluated, or it was run with other software versions
(use the versions recorded in the run's config_snapshot.yaml: the greedy action is a maximum over scores, and
another PyTorch version can change the last digits of those scores).
Products: result/seeds/policy_check/<method>/run<k>/eval_results.csv (the new records) with versions.yaml (the
versions of Python and PyTorch that produced them) and result/seeds/policy_check.csv, one row per run, instance
and decoding with the recorded and the new counts and the columns ``same_orders`` and ``same_decisions``; the
columns ``python`` and ``torch`` of a row are the versions written with the new records of its run, not those
of the machine that writes the table. Runs without a policy file are listed and left out. A run whose new records
exist is not evaluated again, so the command can be repeated; ``--report`` only compares what is there.
With ``--instances`` the check is a quick one on the named instances: the new records go to a temporary folder,
nothing in the repository is written, and every episode is printed with its verdict.
The exit code is 0 when every greedy episode has the recorded number of on-time orders, 1 otherwise.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from result.csvio import write_csv_stable  # noqa: E402

SOURCES = ("best_val_checkpoint.pt", "policy.pt")
KEYS = ["instance_id", "decode", "episode"]
VERSIONS = "versions.yaml"


def default_methods() -> list:
    block = (yaml.safe_load((ROOT / "configs" / "runs.yaml").read_text(encoding="utf-8")) or {}).get("replication") or {}
    return [str(m) for m in block.get("methods") or ["ours"]]


def policy_file(run_dir: Path) -> Path | None:
    return next((run_dir / name for name in SOURCES if (run_dir / name).exists()), None)


def current_versions() -> dict:
    import torch

    return {"python": platform.python_version(), "torch": str(torch.__version__)}


def write_versions(out: Path) -> None:
    """The versions of this interpreter, which is the one that runs the evaluation, next to the new records."""
    (out.parent / VERSIONS).write_text(yaml.safe_dump(current_versions(), sort_keys=True), encoding="utf-8")


def read_versions(out: Path) -> dict:
    """The versions written with the new records ``out``; empty strings when none were written."""
    path = out.parent / VERSIONS
    stored = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
    return {key: str(stored.get(key, "")) for key in ("python", "torch")}


def evaluate(method: str, run: str, source: Path, out: Path, decode: str, episodes: int, tiers, threads: int,
             instances=None) -> int:
    """One evaluation process on ``threads`` CPU threads; the instances are ``instances``, else ``tiers``, else
    the evaluation tiers of the run."""
    out.parent.mkdir(parents=True, exist_ok=True)
    scope = ["--instances", *instances] if instances else (["--tiers", *tiers] if tiers else [])
    cmd = [sys.executable, "eval.py", "--ckpt", str(source), "--decode", decode, "--episodes", str(episodes),
           "--batch-episodes", "1", "--threads", str(threads), "--device", "cpu", "--method", method, "--run-id", run,
           "--out", str(out)] + scope
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    log = out.with_suffix(".log")
    with open(log, "w", encoding="utf-8") as handle:
        code = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
    if code == 0:
        write_versions(out)
    print(f"[{'OK' if code == 0 else 'FAIL'}] {method}/{run}: evaluation {'finished' if code == 0 else 'failed, see ' + str(log)}",
          flush=True)
    return code


def compare(method: str, run: str, recorded: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Recorded against new episodes of one run, matched on instance, decoding and episode number."""
    for frame in (recorded, new):
        frame["episode"] = pd.to_numeric(frame.get("episode", 0), errors="coerce").fillna(0).astype(int)
    columns = KEYS + ["tier", "total_orders", "completed", "decision_count", "fulfillment_rate"]
    left = recorded[[c for c in columns if c in recorded.columns]]
    right = new[[c for c in KEYS + ["completed", "decision_count", "fulfillment_rate"] if c in new.columns]]
    table = left.merge(right, on=KEYS, how="inner", suffixes=("_recorded", "_new"))
    table.insert(0, "run_id", run)
    table.insert(0, "method", method)
    table["same_orders"] = (pd.to_numeric(table["completed_recorded"]) - pd.to_numeric(table["completed_new"])).abs() < 1e-9
    table["same_decisions"] = (pd.to_numeric(table["decision_count_recorded"])
                               - pd.to_numeric(table["decision_count_new"])).abs() < 1e-9
    return table.sort_values(KEYS).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="*", default=None, help="method folders (default: the replication methods)")
    parser.add_argument("--runs", nargs="*", type=int, default=[1, 2, 3], help="run indices (default: 1 2 3)")
    parser.add_argument("--tiers", nargs="*", default=None, help="evaluation tiers (default: those of each run)")
    parser.add_argument("--instances", nargs="*", default=None,
                        help="quick check on these instances only: temporary folder, nothing written to the repository")
    parser.add_argument("--decode", choices=["greedy", "both"], default="greedy")
    parser.add_argument("--episodes", type=int, default=10, help="sampled episodes per instance with --decode both")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="concurrent evaluations")
    parser.add_argument("--out-dir", default="result/seeds/policy_check")
    parser.add_argument("--report", action="store_true", help="compare the records that exist, evaluate nothing")
    args = parser.parse_args()
    quick = bool(args.instances)
    scratch = tempfile.TemporaryDirectory(prefix="verify-policies-") if quick else None
    out_dir = Path(scratch.name) if quick else ROOT / args.out_dir
    methods = args.methods or default_methods()
    jobs, pairs, absent = [], [], []
    for method in methods:
        for k in args.runs:
            run = f"run{k}"
            run_dir = ROOT / "result" / method / run
            recorded = run_dir / "eval_results.csv"
            if not recorded.exists():
                continue
            source = policy_file(run_dir)
            out = out_dir / method / run / "eval_results.csv"
            if source is None and not out.exists():
                absent.append(f"{method}/{run}")
                continue
            pairs.append((method, run, recorded, out))
            if not out.exists() and not args.report:
                jobs.append((method, run, source, out, args.decode, args.episodes, args.tiers, 1, args.instances))
    for name in absent:
        print(f"[SKIP] result/{name}: no policy file ({' or '.join(SOURCES)}), the run cannot be evaluated again", flush=True)
    if not pairs:
        raise SystemExit("[FAIL] no run with a policy file and a recorded evaluation")
    print(f"[RUN] {len(jobs)} evaluation(s) on {args.jobs} process(es); "
          f"{sum(1 for *_, out in pairs if out.exists())} already recorded", flush=True)
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            codes = list(pool.map(lambda job: evaluate(*job), jobs))
        if any(codes):
            raise SystemExit("[FAIL] an evaluation process failed; see the .log files under " + str(out_dir))
    tables = []
    for method, run, recorded, out in pairs:
        if out.exists():
            table = compare(method, run, pd.read_csv(recorded, low_memory=False), pd.read_csv(out, low_memory=False))
            versions = read_versions(out)
            table["python"], table["torch"] = versions["python"], versions["torch"]
            tables.append(table)
    check = pd.concat(tables, ignore_index=True)
    if quick:
        for row in check.itertuples():
            same = row.same_orders and row.same_decisions
            print(f"[{'OK  ' if same else 'FAIL'}] {row.method}/{row.run_id} {row.instance_id} {row.decode}: recorded "
                  f"{row.completed_recorded:g} on-time orders and {row.decision_count_recorded:g} decisions, new "
                  f"{row.completed_new:g} and {row.decision_count_new:g}", flush=True)
    else:
        write_csv_stable(check, out_dir.parent / f"{out_dir.name}.csv")
        print(f"[CHECK] {out_dir.parent / (out_dir.name + '.csv')}")
    for decode, part in check.groupby("decode"):
        runs = part.groupby(["method", "run_id"])["same_orders"].all()
        versions = sorted({f"Python {row.python or 'not recorded'}, PyTorch {row.torch or 'not recorded'}"
                           for row in part[["python", "torch"]].drop_duplicates().itertuples()})
        print(f"[CHECK] {decode}: {int(part['same_orders'].sum())} of {len(part)} episodes with the recorded number of "
              f"on-time orders, {int(part['same_decisions'].sum())} with the recorded number of decisions; "
              f"{int(runs.sum())} of {len(runs)} runs agree on every episode ({'; '.join(versions)})", flush=True)
    greedy = check[check["decode"] == "greedy"]
    if not quick:
        for row in greedy[~greedy["same_orders"]].itertuples():
            print(f"        {row.method}/{row.run_id} {row.instance_id}: recorded {row.completed_recorded:g}, "
                  f"new {row.completed_new:g} on-time orders", flush=True)
    if scratch is not None:
        scratch.cleanup()
    raise SystemExit(0 if bool(greedy["same_orders"].all()) else 1)


if __name__ == "__main__":
    main()

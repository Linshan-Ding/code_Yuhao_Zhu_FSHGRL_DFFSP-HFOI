"""Seed replication: statistics over the independent training runs (seeds) of every learned method (new code).

    python -m result.seeds [--result-dir result] [--runs 1 2 3] [--methods ours nm ...] [--reference ours]
                           [--tier benchmark] [--window 500 1000]

Run k of a method is ``result/<method>/run<k>/`` and was trained with seed k under the configuration of the
paper; nothing else differs between the runs of a method. Run 1 is the base experiment, the further runs are
trained by ``scripts/run_11_train_seeds.py`` and evaluated by ``scripts/run_12_eval_seeds.py``, which also writes
the merged evaluation records ``result/seeds/eval_results.csv`` (every run of every learned method plus the
rule rows). This module turns those records and the training logs into the tables of ``result/seeds/``:

- ``runs.csv``               inventory of the runs: seed, stop reason, iterations, selected checkpoint, wall-clock
                             time, software versions, and whether the recorded configuration equals that of run 1
                             (a seed that is not the run index, a repeated seed or a different configuration
                             aborts the aggregation: such runs are not a seed replication);
- ``integer_check.csv``      S x episodes x mean eta is the number of on-time orders in every
                             (instance, method, run, decoding) group (a violation aborts);
- ``seed_summary.csv``       per tier, decoding and method: the mean fulfilment of each run over the instances of
                             the tier, and the mean, standard deviation, minimum and maximum over the runs;
- ``seed_per_instance.csv``  per instance of every tier and method: the greedy fulfilment of each run and the mean
                             and standard deviation over the runs (a rule: its value);
- ``seed_paired.csv``        the reference method against every comparator on the paired tier: difference of the
                             run means per run and over all pairings of a reference run with a comparator run,
                             whether the two ranges of run means are separated, and the paired Wilcoxon test
                             (exact, Holm-adjusted) on the per-instance means over the runs;
- ``seed_friedman.csv``      Friedman mean ranks of the methods on the per-instance means over the runs;
- ``seed_factorial.csv``     the 2 x 2 design of the fluid guidance (node features x candidate mask): the effect of
                             the mask with and without the features, of the features with and without the mask, of
                             both together and their interaction, per run and over the runs, for three readouts
                             (greedy and sampled decoding on the paired tier, and the training-pool window);
- ``seed_training_window.csv`` / ``seed_training_paired.csv`` / ``seed_training_curve.csv``
                             the training-pool readout: after every update the current policy runs one greedy
                             episode on the pool instance of that iteration (curve.csv); every method meets the
                             same instances in the same order, so the iterations of a window are paired
                             observations that do not depend on the choice of a checkpoint. The files hold the
                             window mean of every run, the paired differences to the reference with a bootstrap
                             interval over the instances, and block means of the curves for the figure;
- ``seed_mask_stats.csv``    activity of the fluid mask per run: pruned share and removed pairs per episode during
                             training (log.csv) and in the greedy evaluation of the paired tier.

``mask_switch_table`` serves the optional diagnostic of ``scripts/run_14_mask_switch.py`` (``mask_switch.csv``).

Conventions: fulfilment rates are fractions, differences are percentage points oriented so that a positive value
favours the first-named method; the standard deviation over runs uses n - 1; with a single run it is empty.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from result.aggregate import integer_check, load_eval_results  # noqa: E402
from result.csvio import write_csv_stable  # noqa: E402
from result.stats import RULE_METHODS, friedman, holm, method_label, wilcoxon_exact  # noqa: E402

LEARNED_METHODS = ("ours", "nfe", "nm", "nf", "ng", "na", "hsddqn", "hgnn_ppo")
COMPLETE_REASONS = ("max_iterations", "early_stop")
# 2 x 2 design of the fluid guidance: (node features, candidate mask) -> method id
FLUID_DESIGN = {("on", "on"): "ours", ("off", "on"): "nfe", ("on", "off"): "nm", ("off", "off"): "nf"}
EFFECTS = [  # (key, first method, second method, description); the effect is first - second
    ("mask_with_features", "ours", "nm", "Mask, fluid features on"),
    ("mask_without_features", "nfe", "nf", "Mask, fluid features off"),
    ("features_with_mask", "ours", "nfe", "Fluid features, mask on"),
    ("features_without_mask", "nm", "nf", "Fluid features, mask off"),
    ("fluid_guidance", "ours", "nf", "Fluid features and mask together"),
]
# keys of the recorded train_paras that do not change the training of a run: labels, bookkeeping, devices,
# visualisation and the collector layout (numerically identical, tests/test_collector.py)
NEUTRAL_KEYS = {"experiment_name", "resume", "checkpoint_interval", "checkpoint_every", "rollout_device",
                "update_device", "collector_workers", "collector_start_method", "train_confirmed", "viz", "viz_name",
                "visdom_server", "visdom_port", "viz_update_interval", "viz_metrics"}
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 10000, 0
PP = 100.0


# ------------------------------------------------------------------ run inventory

def run_name(run) -> str:
    return str(run) if str(run).startswith("run") else f"run{int(run)}"


def run_index(name) -> int:
    return int(str(name).replace("run", ""))


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}


def config_diff(reference: dict, other: dict, neutral=NEUTRAL_KEYS) -> dict:
    """Keys of two recorded ``train_paras`` dictionaries whose values differ, without the neutral keys:
    ``{key: (reference value, other value)}``; empty when the two runs were trained under one configuration."""
    absent = "<absent>"
    keys = (set(reference) | set(other)) - set(neutral)
    return {key: (reference.get(key, absent), other.get(key, absent)) for key in sorted(keys)
            if reference.get(key, absent) != other.get(key, absent)}


def run_inventory(result_dir: Path, methods, runs) -> pd.DataFrame:
    """One row per (method, run) with the facts recorded by the trainer; absent runs have ``present`` False."""
    rows = []
    for method in methods:
        base = _read_yaml(result_dir / method / run_name(min(runs)) / "config_snapshot.yaml")
        for run in runs:
            run_dir = result_dir / method / run_name(run)
            snapshot = _read_yaml(run_dir / "config_snapshot.yaml")
            meta = _read_yaml(run_dir / "train_meta.yaml")
            row = {"method": method, "run_id": run_name(run), "present": bool(snapshot or meta),
                   "complete": str(meta.get("stop_reason", "")) in COMPLETE_REASONS,
                   "seed": snapshot.get("seed"), "stop_reason": meta.get("stop_reason"),
                   "iterations": (int(meta["last_iteration"]) + 1) if meta.get("last_iteration") is not None else None,
                   "resumed": bool(meta.get("start_iteration", 0)), "best_val_iteration": meta.get("best_val_iteration"),
                   "best_val_fulfillment": meta.get("best_val_fulfillment"),
                   "wall_clock_h": round(float(meta["wall_time_s"]) / 3600.0, 2) if meta.get("wall_time_s") is not None else None,
                   "python": snapshot.get("python"), "torch": snapshot.get("torch"),
                   "update_device": snapshot.get("update_device"), "fluid_backend": snapshot.get("fluid_backend"),
                   "git_commit": snapshot.get("git_commit"), "code_fingerprint": snapshot.get("code_fingerprint"),
                   "evaluated": (run_dir / "eval_results.csv").exists(), "policy_file": (run_dir / "policy.pt").exists()}
            diff = config_diff(base.get("train_paras") or {}, snapshot.get("train_paras") or {}) if snapshot and base else {}
            row["config_equals_first_run"] = (not diff) if snapshot and base else None
            row["config_differences"] = "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.items())
            rows.append(row)
    return pd.DataFrame(rows)


def check_inventory(inventory: pd.DataFrame) -> list:
    """Reasons why the present runs are not a seed replication (empty when they are): a seed that is not the run
    index, a seed used twice by one method, or a configuration that differs from the first run of the method."""
    problems = []
    present = inventory[inventory["present"]]
    for _, row in present.iterrows():
        if row["seed"] is None or pd.isna(row["seed"]) or int(row["seed"]) != run_index(row["run_id"]):
            problems.append(f"{row['method']}/{row['run_id']}: seed {row['seed']} is not the run index")
        if row["config_equals_first_run"] is False:
            problems.append(f"{row['method']}/{row['run_id']}: configuration differs from the first run "
                            f"({row['config_differences']})")
    for method, group in present.groupby("method"):
        seeds = [s for s in group["seed"] if s is not None and not pd.isna(s)]
        if len(set(seeds)) < len(seeds):
            problems.append(f"{method}: a seed is used by more than one run ({sorted(seeds)})")
    return problems


# ------------------------------------------------------------------ evaluation points

def run_points(frame: pd.DataFrame, learned) -> pd.DataFrame:
    """Per (tier, method, run, decoding, instance) mean fulfilment. Learned methods keep their runs and their two
    decodings (``greedy``: one episode, ``sample``: the mean of the sampled episodes); a rule has no training
    run, so all its episodes of an instance are averaged into the single run ``rule`` with decoding ``greedy``."""
    data = frame.copy()
    data["fulfillment_rate"] = pd.to_numeric(data["fulfillment_rate"], errors="coerce")
    is_learned = data["method"].isin(list(learned))
    rules = data[~is_learned].copy()
    rules["run_id"], rules["decode"] = "rule", "greedy"
    data = pd.concat([data[is_learned], rules], ignore_index=True)
    keys = ["tier", "method", "run_id", "decode", "instance_id"]
    meta = data.drop_duplicates("instance_id").set_index("instance_id")[["ddt", "scale"]]
    points = data.groupby(keys, sort=True)["fulfillment_rate"].mean().reset_index()
    return points.join(meta, on="instance_id")


def run_means(points: pd.DataFrame, tier: str, decode: str = "greedy") -> pd.DataFrame:
    """Methods x runs matrix of the mean fulfilment over the instances of ``tier`` (NaN for an absent run)."""
    part = points[(points["tier"] == tier) & (points["decode"] == decode)]
    return part.groupby(["method", "run_id"])["fulfillment_rate"].mean().unstack("run_id")


def _spread(values) -> dict:
    values = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if values.size == 0:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "n_runs": 0}
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if values.size > 1 else np.nan,
            "min": float(values.min()), "max": float(values.max()), "n_runs": int(values.size)}


def seed_summary(points: pd.DataFrame, learned, runs) -> pd.DataFrame:
    """One row per (tier, decoding, method): the run means and their mean, standard deviation and range."""
    names = [run_name(r) for r in runs]
    rows = []
    for (tier, decode), part in points.groupby(["tier", "decode"], sort=True):
        matrix = part.groupby(["method", "run_id"])["fulfillment_rate"].mean().unstack("run_id")
        counts = part.groupby("method")["instance_id"].nunique()
        for method in matrix.index:
            learned_method = method in learned
            values = [matrix.loc[method].get(n, np.nan) for n in names] if learned_method else [matrix.loc[method].get("rule", np.nan)]
            row = {"tier": tier, "decode": decode, "method": method, "label": method_label(method),
                   "kind": "learned" if learned_method else "rule", "n_instances": int(counts.get(method, 0))}
            row.update({n: (matrix.loc[method].get(n, np.nan) if learned_method else np.nan) for n in names})
            row.update(_spread(values))
            if not learned_method:
                row["std"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def per_instance_table(points: pd.DataFrame, learned, runs) -> pd.DataFrame:
    """Greedy fulfilment per instance and method on every tier: for a learned method one column per run with
    the mean and the standard deviation over the runs, for a rule its value in ``mean``."""
    names = [run_name(r) for r in runs]
    part = points[points["decode"] == "greedy"]
    if part.empty:
        return pd.DataFrame()
    wide = part.pivot_table(index=["tier", "instance_id", "ddt", "scale", "method"], columns="run_id",
                            values="fulfillment_rate")
    present = [n for n in names if n in wide.columns]
    out = wide.reindex(columns=names)
    out["mean"] = wide[present].mean(axis=1)
    out["std"] = wide[present].std(axis=1, ddof=1) if len(present) > 1 else np.nan
    if "rule" in wide.columns:
        out["mean"] = out["mean"].where(wide[present].notna().any(axis=1), wide["rule"])
    out = out.reset_index()
    out.insert(5, "kind", np.where(out["method"].isin(list(learned)), "learned", "rule"))
    return out.sort_values(["tier", "ddt", "scale", "instance_id", "method"]).reset_index(drop=True)


def instance_means(points: pd.DataFrame, tier: str, decode: str = "greedy") -> pd.DataFrame:
    """Instances x methods matrix of the fulfilment averaged over the runs of each method."""
    part = points[(points["tier"] == tier) & (points["decode"] == decode)]
    return part.groupby(["instance_id", "method"])["fulfillment_rate"].mean().unstack("method")


# ------------------------------------------------------------------ comparisons over the runs

def pairings(first, second) -> dict:
    """All differences ``a - b`` of a value of ``first`` and a value of ``second`` (run means of two methods):
    count, number of positive ones, minimum and maximum, in percentage points."""
    a = np.asarray([v for v in first if not np.isnan(v)], dtype=float)
    b = np.asarray([v for v in second if not np.isnan(v)], dtype=float)
    if a.size == 0 or b.size == 0:
        return {"pairs": 0, "positive": 0, "min_pp": np.nan, "max_pp": np.nan}
    diff = (a[:, None] - b[None, :]).ravel() * PP
    return {"pairs": int(diff.size), "positive": int((np.round(diff, 9) > 0).sum()),
            "min_pp": float(diff.min()), "max_pp": float(diff.max())}


def seed_paired(points: pd.DataFrame, tier: str, reference: str, learned, runs, decode: str = "greedy") -> pd.DataFrame:
    """The reference method against every other method on ``tier`` (see the module docstring)."""
    names = [run_name(r) for r in runs]
    means = run_means(points, tier, decode)
    per_instance = instance_means(points, tier, decode)
    part = points[(points["tier"] == tier) & (points["decode"] == decode)]
    by_run = part.set_index(["method", "run_id", "instance_id"])["fulfillment_rate"]
    if reference not in means.index:
        return pd.DataFrame()
    ref_runs = [means.loc[reference].get(n, np.nan) for n in names]
    order = [m for m in list(learned) + list(RULE_METHODS) if m in means.index and m != reference]
    order += sorted(set(means.index) - set(order) - {reference})
    rows = []
    for comparator in order:
        learned_comp = comparator in learned
        comp_runs = [means.loc[comparator].get(n, np.nan) for n in names] if learned_comp else [means.loc[comparator].get("rule", np.nan)]
        row = {"reference": reference, "comparator": comparator, "comparator_label": method_label(comparator),
               "kind": "learned" if learned_comp else "rule",
               "reference_mean": float(np.nanmean(ref_runs)), "comparator_mean": float(np.nanmean(comp_runs))}
        deltas = []
        for position, name in enumerate(names):          # same run index (rules: the single rule value)
            a = ref_runs[position]
            b = comp_runs[position] if learned_comp else comp_runs[0]
            delta = (a - b) * PP if not (np.isnan(a) or np.isnan(b)) else np.nan
            row[f"delta_{name}_pp"] = delta
            deltas.append(delta)
            wtl = ""
            if not np.isnan(delta):
                mine = by_run.loc[(reference, name)]
                theirs = by_run.loc[(comparator, name if learned_comp else "rule")]
                mine, theirs = mine.align(theirs, join="inner")
                diff = (mine - theirs).round(9)
                wtl = f"{int((diff > 0).sum())}/{int((diff == 0).sum())}/{int((diff < 0).sum())}"
            row[f"wtl_{name}"] = wtl
        valid = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
        row["delta_mean_pp"] = (row["reference_mean"] - row["comparator_mean"]) * PP
        row["delta_std_pp"] = float(valid.std(ddof=1)) if valid.size > 1 else np.nan
        row["runs_positive"] = int((np.round(valid, 9) > 0).sum())
        row["runs_compared"] = int(valid.size)
        cross = pairings(ref_runs, comp_runs)
        row.update({"pairings": cross["pairs"], "pairings_positive": cross["positive"],
                    "pairing_min_pp": cross["min_pp"], "pairing_max_pp": cross["max_pp"],
                    "ranges_separated": bool(cross["pairs"] and cross["min_pp"] > 0)})
        mine, theirs = per_instance[reference].align(per_instance[comparator], join="inner")
        mine, theirs = mine.dropna().align(theirs.dropna(), join="inner")
        test = wilcoxon_exact((mine - theirs).values, decimals=6)
        row.update({"n_instances": int(mine.size), "n": test["n"], "wins": test["wins"], "ties": test["n_zero"],
                    "losses": test["losses"], "r_plus": test["r_plus"], "r_minus": test["r_minus"],
                    "p_value": test["p_value"], "exact": test["exact"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm(table["p_value"].tolist())
    return table


def seed_friedman(points: pd.DataFrame, tier: str, reference: str, learned) -> pd.DataFrame:
    """Friedman test over the methods on the per-instance means over the runs (rank 1 = highest fulfilment)."""
    matrix = instance_means(points, tier)
    order = [reference] + [m for m in list(learned) + list(RULE_METHODS) if m in matrix.columns and m != reference]
    matrix = matrix[[m for m in order if m in matrix.columns]].dropna()
    if matrix.shape[1] < 3 or matrix.shape[0] < 2:
        return pd.DataFrame()
    result = friedman(-matrix.values)
    table = pd.DataFrame({"method": matrix.columns, "mean_rank": result["mean_ranks"]})
    table["statistic"], table["p_value"], table["n_instances"] = result["statistic"], result["p_value"], result["n_blocks"]
    return table


def factorial_effects(readouts: dict, runs) -> pd.DataFrame:
    """Effects of the 2 x 2 fluid design. ``readouts`` maps a readout name to a methods x runs matrix of run means
    (fractions). Per effect and readout: the difference per run index, the difference of the means over the runs,
    the standard deviation of the per-run differences and the range over all pairings of a run of the first
    method with a run of the second; the interaction is (mask with features) - (mask without features)."""
    names = [run_name(r) for r in runs]
    rows = []
    for readout, matrix in readouts.items():
        if matrix is None or matrix.empty:
            continue

        def values(method: str) -> list:
            return [matrix.loc[method].get(n, np.nan) if method in matrix.index else np.nan for n in names]

        for key, first, second, description in EFFECTS:
            a, b = values(first), values(second)
            if np.all(np.isnan(a)) or np.all(np.isnan(b)):
                continue
            deltas = [(x - y) * PP for x, y in zip(a, b)]
            valid = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
            cross = pairings(a, b)
            row = {"readout": readout, "effect": key, "description": description, "first": first, "second": second}
            row.update({f"delta_{n}_pp": d for n, d in zip(names, deltas)})
            row.update({"delta_mean_pp": (np.nanmean(a) - np.nanmean(b)) * PP,
                        "delta_std_pp": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                        "runs_positive": int((np.round(valid, 9) > 0).sum()), "runs_compared": int(valid.size),
                        "pairings": cross["pairs"], "pairings_positive": cross["positive"],
                        "pairing_min_pp": cross["min_pp"], "pairing_max_pp": cross["max_pp"]})
            rows.append(row)
        design = [values(m) for m in ("ours", "nm", "nfe", "nf")]
        if not any(np.all(np.isnan(v)) for v in design):
            ours, nm, nfe, nf = design
            deltas = [((o - m) - (e - f)) * PP for o, m, e, f in zip(ours, nm, nfe, nf)]
            valid = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
            row = {"readout": readout, "effect": "interaction", "description": "Interaction of features and mask",
                   "first": "ours - nm", "second": "nfe - nf"}
            row.update({f"delta_{n}_pp": d for n, d in zip(names, deltas)})
            row.update({"delta_mean_pp": ((np.nanmean(ours) - np.nanmean(nm)) - (np.nanmean(nfe) - np.nanmean(nf))) * PP,
                        "delta_std_pp": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                        "runs_positive": int((np.round(valid, 9) > 0).sum()), "runs_compared": int(valid.size),
                        "pairings": 0, "pairings_positive": 0, "pairing_min_pp": np.nan, "pairing_max_pp": np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ training-pool readout

def training_curves(result_dir: Path, methods, runs) -> pd.DataFrame:
    """Greedy fulfilment of the current policy on the pool instance of every iteration, from curve.csv of each
    run: columns method, run_id, epoch, instance_id, fulfillment_rate (one row per iteration; when a run evaluates
    several instances per iteration their mean is taken and the instance id is left empty)."""
    frames = []
    for method in methods:
        for run in runs:
            path = result_dir / method / run_name(run) / "curve.csv"
            if not path.exists():
                continue
            curve = pd.read_csv(path)
            curve["fulfillment_rate"] = 1.0 - pd.to_numeric(curve["obj"], errors="coerce")
            per_epoch = curve.groupby("epoch").agg(fulfillment_rate=("fulfillment_rate", "mean"),
                                                   n=("instance_id", "size"), instance_id=("instance_id", "first"))
            per_epoch.loc[per_epoch["n"] > 1, "instance_id"] = ""
            per_epoch = per_epoch.drop(columns="n").reset_index()
            per_epoch.insert(0, "run_id", run_name(run))
            per_epoch.insert(0, "method", method)
            frames.append(per_epoch)
    if not frames:
        return pd.DataFrame(columns=["method", "run_id", "epoch", "instance_id", "fulfillment_rate"])
    return pd.concat(frames, ignore_index=True)


def window_means(curves: pd.DataFrame, window) -> pd.DataFrame:
    """Methods x runs matrix of the mean greedy fulfilment over the iterations ``window = [first, last)``."""
    first, last = window
    part = curves[(curves["epoch"] >= first) & (curves["epoch"] < last)]
    return part.groupby(["method", "run_id"])["fulfillment_rate"].mean().unstack("run_id")


def bootstrap_interval(differences, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple:
    """95 % percentile interval of the mean of ``differences`` by resampling the observations (fixed seed)."""
    values = np.asarray(differences, dtype=float)
    values = values[~np.isnan(values)]
    if values.size < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    chunk = max(1, min(samples, 2_000_000 // values.size))          # bounded memory
    for start in range(0, samples, chunk):
        size = min(chunk, samples - start)
        means[start:start + size] = values[rng.integers(0, values.size, size=(size, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def training_window_tables(curves: pd.DataFrame, window, reference: str, methods, runs) -> tuple:
    """``(window, paired)``: the window mean of every run with the summary over the runs, and for every other
    method the paired differences to the reference per run index (same iterations, same pool instances): mean in
    percentage points, bootstrap interval over the instances, wins / ties / losses, plus the mean over the runs
    and the range over all pairings of window means."""
    names = [run_name(r) for r in runs]
    first, last = window
    part = curves[(curves["epoch"] >= first) & (curves["epoch"] < last)]
    matrix = window_means(curves, window)
    rows = []
    for method in [m for m in methods if m in matrix.index]:
        values = [matrix.loc[method].get(n, np.nan) for n in names]
        row = {"method": method, "label": method_label(method), "window_first": first, "window_last": last,
               "n_iterations": int(part[part["method"] == method].groupby("run_id")["epoch"].nunique().max())}
        row.update({n: v for n, v in zip(names, values)})
        row.update(_spread(values))
        rows.append(row)
    window_table = pd.DataFrame(rows)
    paired_rows = []
    by_run = {key: group.set_index("epoch") for key, group in part.groupby(["method", "run_id"])}
    if reference in matrix.index:
        ref_values = [matrix.loc[reference].get(n, np.nan) for n in names]
        for comparator in [m for m in methods if m in matrix.index and m != reference]:
            comp_values = [matrix.loc[comparator].get(n, np.nan) for n in names]
            row = {"reference": reference, "comparator": comparator, "comparator_label": method_label(comparator),
                   "window_first": first, "window_last": last}
            deltas = []
            for name in names:
                mine, theirs = by_run.get((reference, name)), by_run.get((comparator, name))
                if mine is None or theirs is None:
                    row.update({f"delta_{name}_pp": np.nan, f"ci_low_{name}_pp": np.nan, f"ci_high_{name}_pp": np.nan,
                                f"wtl_{name}": "", f"same_instances_{name}": ""})
                    deltas.append(np.nan)
                    continue
                joined = mine[["fulfillment_rate", "instance_id"]].merge(
                    theirs[["fulfillment_rate", "instance_id"]], left_index=True, right_index=True, how="inner",
                    suffixes=("_ref", "_cmp"))
                diff = (joined["fulfillment_rate_ref"] - joined["fulfillment_rate_cmp"]).round(9)
                low, high = bootstrap_interval(diff.values)
                same = bool((joined["instance_id_ref"].astype(str) == joined["instance_id_cmp"].astype(str)).all())
                row.update({f"delta_{name}_pp": float(diff.mean() * PP), f"ci_low_{name}_pp": low * PP,
                            f"ci_high_{name}_pp": high * PP,
                            f"wtl_{name}": f"{int((diff > 0).sum())}/{int((diff == 0).sum())}/{int((diff < 0).sum())}",
                            f"same_instances_{name}": same})
                deltas.append(float(diff.mean() * PP))
            valid = np.asarray([d for d in deltas if not np.isnan(d)], dtype=float)
            cross = pairings(ref_values, comp_values)
            row.update({"delta_mean_pp": (np.nanmean(ref_values) - np.nanmean(comp_values)) * PP,
                        "delta_std_pp": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                        "runs_positive": int((np.round(valid, 9) > 0).sum()), "runs_compared": int(valid.size),
                        "pairings": cross["pairs"], "pairings_positive": cross["positive"],
                        "pairing_min_pp": cross["min_pp"], "pairing_max_pp": cross["max_pp"]})
            paired_rows.append(row)
    return window_table, pd.DataFrame(paired_rows)


def curve_blocks(curves: pd.DataFrame, block: int = 50) -> pd.DataFrame:
    """Block means of the training-pool curves for the figure: per method and block of ``block`` iterations the
    mean of each run, and the mean, minimum and maximum over the runs."""
    if curves.empty:
        return pd.DataFrame()
    data = curves.copy()
    data["block_start"] = (data["epoch"] // block) * block
    per_run = data.groupby(["method", "block_start", "run_id"])["fulfillment_rate"].mean().unstack("run_id")
    out = per_run.copy()
    out["mean"], out["min"], out["max"] = per_run.mean(axis=1), per_run.min(axis=1), per_run.max(axis=1)
    out["n_runs"] = per_run.notna().sum(axis=1)
    out = out.reset_index()
    out.insert(2, "block_end", out["block_start"] + block)
    return out


# ------------------------------------------------------------------ mask activity

def mask_statistics(result_dir: Path, frame: pd.DataFrame, methods, runs, tier: str) -> pd.DataFrame:
    """Activity of the fluid mask per run of every method that uses it: during training (log.csv: candidate pairs
    per decision before and after the mask, transitions per iteration) and in the greedy evaluation of ``tier``."""
    rows = []
    numeric = {c: pd.to_numeric(frame[c], errors="coerce") for c in
               ("candidate_pairs_mean", "masked_pairs_mean", "mask_fallback_rate", "decision_count") if c in frame.columns}
    for method in methods:
        for run in runs:
            run_dir = result_dir / method / run_name(run)
            snapshot = _read_yaml(run_dir / "config_snapshot.yaml")
            paras = snapshot.get("train_paras") or {}
            if not snapshot or not bool(paras.get("fluid_mask", False)):
                continue
            row = {"method": method, "label": method_label(method), "run_id": run_name(run),
                   "mask_threshold": paras.get("fluid_mask_threshold")}
            log_path = run_dir / "log.csv"
            if log_path.exists():
                log = pd.read_csv(log_path)
                before = pd.to_numeric(log.get("candidate_pairs_mean"), errors="coerce")
                after = pd.to_numeric(log.get("masked_pairs_mean"), errors="coerce")
                steps = pd.to_numeric(log["env_steps"], errors="coerce")
                transitions = steps.diff().fillna(steps.iloc[0])
                episodes = float(paras.get("num_envs") or paras.get("num_workers") or 1)
                removed = (before - after) * transitions
                pruned = (before - after) / before.where(before > 0) * PP
                row.update({"train_pruned_pct_mean": float(pruned.mean()), "train_pruned_pct_max": float(pruned.max()),
                            "train_removed_pairs_per_episode": float(removed.mean() / episodes),
                            "train_removed_pairs_total": float(removed.sum()),
                            "train_iterations_with_removal": int((removed > 1e-9).sum()),
                            "train_iterations": int(len(log))})
            if numeric and {"candidate_pairs_mean", "masked_pairs_mean", "decision_count"} <= set(numeric):
                mask = ((frame["method"] == method) & (frame["run_id"] == run_name(run)) & (frame["tier"] == tier)
                        & (frame["decode"] == "greedy"))
                if mask.any():
                    before, after = numeric["candidate_pairs_mean"][mask], numeric["masked_pairs_mean"][mask]
                    removed = (before - after) * numeric["decision_count"][mask]
                    row.update({"eval_pairs_before": float(before.mean()), "eval_pairs_after": float(after.mean()),
                                "eval_pruned_pct": float((before.mean() - after.mean()) / before.mean() * PP),
                                "eval_removed_pairs_per_episode": float(removed.mean()),
                                "eval_removed_pairs_max": float(removed.max()),
                                "eval_episodes_with_removal": int((removed > 1e-9).sum()),
                                "eval_episodes": int(mask.sum()),
                                "eval_fallback_rate": float(numeric["mask_fallback_rate"][mask].mean())
                                if "mask_fallback_rate" in numeric else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def mask_switch_table(on: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """The fluid mask switched off at evaluation time (scripts/run_14_mask_switch.py). ``on`` and ``off`` are
    evaluation records of the same policies on the same instances with the mask on (the regular evaluation) and
    off. One row per (run, instance): greedy fulfilment and number of decisions under both settings, whether
    the two greedy episodes agree in both, the mean sampled fulfilment under both settings and the pairs the mask
    removed in the greedy episode; plus one row per run with ``instance_id`` = ``all`` (means, and the number of
    instances whose greedy episodes agree in ``same_greedy``)."""
    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        for column in ("fulfillment_rate", "decision_count", "candidate_pairs_mean", "masked_pairs_mean"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
        return data

    on, off = prepare(on), prepare(off)
    rows = []
    for run_id in sorted(set(on["run_id"]) & set(off["run_id"]), key=run_index):
        a, b = on[on["run_id"] == run_id], off[off["run_id"] == run_id]
        greedy_a = a[a["decode"] == "greedy"].set_index("instance_id")
        greedy_b = b[b["decode"] == "greedy"].set_index("instance_id")
        sampled_a = a[a["decode"] == "sample"].groupby("instance_id")["fulfillment_rate"].mean()
        sampled_b = b[b["decode"] == "sample"].groupby("instance_id")["fulfillment_rate"].mean()
        per_run = []
        for instance in [i for i in greedy_a.index if i in greedy_b.index]:
            x, y = greedy_a.loc[instance], greedy_b.loc[instance]
            per_run.append({
                "run_id": run_id, "instance_id": instance, "ddt": x.get("ddt"), "scale": x.get("scale"),
                "eta_on": float(x["fulfillment_rate"]), "eta_off": float(y["fulfillment_rate"]),
                "decisions_on": int(x["decision_count"]), "decisions_off": int(y["decision_count"]),
                "same_greedy": int(round(float(x["fulfillment_rate"]) - float(y["fulfillment_rate"]), 9) == 0
                                   and int(x["decision_count"]) == int(y["decision_count"])),
                "sampled_on": float(sampled_a.get(instance, np.nan)), "sampled_off": float(sampled_b.get(instance, np.nan)),
                "removed_pairs_on": float((x["candidate_pairs_mean"] - x["masked_pairs_mean"]) * x["decision_count"])})
        if not per_run:
            continue
        rows += per_run
        table = pd.DataFrame(per_run)
        total = {"run_id": run_id, "instance_id": "all", "ddt": np.nan, "scale": np.nan,
                 "same_greedy": int(table["same_greedy"].sum())}
        total.update({c: float(table[c].mean()) for c in ("eta_on", "eta_off", "decisions_on", "decisions_off",
                                                           "sampled_on", "sampled_off", "removed_pairs_on")})
        total["n_instances"] = int(len(table))
        rows.append(total)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ driver

def integer_check_runs(frame: pd.DataFrame, learned) -> pd.DataFrame:
    """``integer_check`` of result/aggregate.py per training run: the run id joins the method of a learned method."""
    data = frame.copy()
    learned_rows = data["method"].isin(list(learned))
    data.loc[learned_rows, "method"] = data.loc[learned_rows, "method"] + "/" + data.loc[learned_rows, "run_id"].astype(str)
    return integer_check(data)


def aggregate_seeds(result_dir: Path, eval_path: Path, out_dir: Path, methods=LEARNED_METHODS, runs=(1, 2, 3),
                    reference: str = "ours", tier: str = "benchmark", window=(500, 1000), strict: bool = True) -> dict:
    """Write every table of the module docstring into ``out_dir`` and return ``{name: path}``. ``strict`` aborts
    when the runs are not a seed replication (``check_inventory``); absent runs are reported, not an error."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = sorted(int(r) for r in runs)
    methods = [m for m in methods]
    written = {}

    def put(name: str, table: pd.DataFrame) -> None:
        if table is None or table.empty:
            return
        write_csv_stable(table, out_dir / f"{name}.csv")
        written[name] = out_dir / f"{name}.csv"

    inventory = run_inventory(result_dir, methods, runs)
    put("runs", inventory)
    problems = check_inventory(inventory)
    if problems and strict:
        raise SystemExit("[FAIL] the runs are not a seed replication:\n  " + "\n  ".join(problems))
    for problem in problems:
        print(f"[WARN] {problem}")

    raw = load_eval_results(eval_path)                    # honours FSHGRL_EXCLUDE_METHODS like every other table
    keep = raw["method"].isin(methods) & raw["run_id"].isin([run_name(r) for r in runs])
    raw = raw[keep | ~raw["method"].isin(list(LEARNED_METHODS) + list(methods))].reset_index(drop=True)
    check = integer_check_runs(raw, methods)
    put("integer_check", check)
    if not check.empty and not check["ok"].all():
        bad = check[~check["ok"]]
        raise SystemExit(f"[FAIL] integer consistency fails for {len(bad)} group(s); see {out_dir / 'integer_check.csv'}\n"
                         f"{bad.head(10).to_string(index=False)}")

    points = run_points(raw, methods)
    put("seed_summary", seed_summary(points, methods, runs))
    put("seed_per_instance", per_instance_table(points, methods, runs))
    put("seed_paired", seed_paired(points, tier, reference, methods, runs))
    put("seed_friedman", seed_friedman(points, tier, reference, methods))

    curves = training_curves(result_dir, methods, runs)
    window_table, window_paired = training_window_tables(curves, window, reference, methods, runs)
    put("seed_training_window", window_table)
    put("seed_training_paired", window_paired)
    put("seed_training_curve", curve_blocks(curves, block=max(1, (window[1] - window[0]) // 10)))

    readouts = {"benchmark_greedy" if tier == "benchmark" else f"{tier}_greedy": run_means(points, tier, "greedy"),
                "benchmark_sampled" if tier == "benchmark" else f"{tier}_sampled": run_means(points, tier, "sample"),
                "training_window": window_means(curves, window) if not curves.empty else pd.DataFrame()}
    put("seed_factorial", factorial_effects(readouts, runs))
    put("seed_mask_stats", mask_statistics(result_dir, raw, methods, runs, tier))
    return written


def report(inventory: pd.DataFrame, runs) -> str:
    """Console summary of the run inventory: complete and evaluated runs per method, and what is missing."""
    lines = []
    for method, group in inventory.groupby("method", sort=False):
        marks = []
        for _, row in group.iterrows():
            state = "ok" if row["complete"] and row["evaluated"] else ("trained" if row["complete"] else
                                                                      ("running" if row["present"] else "absent"))
            marks.append(f"{row['run_id']}:{state}")
        lines.append(f"  {method:<9} " + "  ".join(marks))
    ready = inventory[inventory["complete"] & inventory["evaluated"]]
    total = len(inventory)
    head = (f"[SEEDS] {len(ready)} of {total} runs trained and evaluated"
            + ("" if len(ready) == total else " -- INCOMPLETE: the tables use the runs that exist"))
    return "\n".join([head] + lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result-dir", default="result")
    parser.add_argument("--eval", default=None, help="merged evaluation records (default: <result-dir>/seeds/eval_results.csv)")
    parser.add_argument("--out-dir", default=None, help="default: <result-dir>/seeds")
    parser.add_argument("--methods", nargs="*", default=list(LEARNED_METHODS))
    parser.add_argument("--runs", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--reference", default="ours")
    parser.add_argument("--tier", default="benchmark", help="tier of the paired tables")
    parser.add_argument("--window", nargs=2, type=int, default=[500, 1000], metavar=("FIRST", "LAST"),
                        help="iterations [FIRST, LAST) of the training-pool readout")
    parser.add_argument("--allow-mixed-runs", action="store_true",
                        help="report runs with a wrong seed or another configuration instead of aborting")
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    result_dir = result_dir if result_dir.is_absolute() else ROOT / result_dir
    out_dir = Path(args.out_dir) if args.out_dir else result_dir / "seeds"
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    eval_path = Path(args.eval) if args.eval else out_dir / "eval_results.csv"
    eval_path = eval_path if eval_path.is_absolute() else ROOT / eval_path
    if not eval_path.exists():
        raise SystemExit(f"[FAIL] {eval_path} not found: run scripts/run_12_eval_seeds.py first")
    written = aggregate_seeds(result_dir, eval_path, out_dir, args.methods, args.runs, args.reference, args.tier,
                              tuple(args.window), strict=not args.allow_mixed_runs)
    for name, path in written.items():
        print(f"[SEEDS] {name}: {path}")
    print(report(pd.read_csv(out_dir / "runs.csv"), args.runs))


if __name__ == "__main__":
    main()

"""LaTeX table bodies of the seed replication from result/seeds/*.csv (written by result/seeds.py; new code).
Zero-argument; booktabs tabular bodies under paper_assets/tables/ (FSHGRL_TABLE_DIR) from result/seeds/
(FSHGRL_RESULT_DIR), each with a CSV twin of the same name:

- seed_replication.tex        every method on the fifteen test configurations: the mean fulfilment of each training
                              run (seed), the mean and the standard deviation over the runs, the difference of
                              FSHGRL to the method, in how many runs FSHGRL is higher (same run index) and in how
                              many pairings of an FSHGRL run with a run of the method;
- seed_paired.tex             FSHGRL against every comparator on the per-configuration means over the runs: paired
                              Wilcoxon test with Holm correction (the layout of wilcoxon.tex);
- seed_factorial.tex          the 2 x 2 design of the fluid guidance: the effect of the mask with and without the
                              fluid features, of the features with and without the mask, of both together and
                              their interaction, per run and as the mean over the runs, on the test configurations
                              (greedy decoding) and in the training-pool window;
- seed_training_window.tex    the training-pool readout: mean greedy fulfilment of every run over the window, the
                              mean and standard deviation over the runs and the difference of FSHGRL to the method
                              with the range over the pairings of runs;
- seed_mask_statistics.tex    activity of the fluid mask per run: pruned share and removed pairs per episode in
                              training and in the greedy evaluation of the test configurations;
- seed_per_instance.tex       the fifteen test configurations x the learned methods: mean over the runs;
- seed_generalization_<tier>.tex  the other evaluation tiers (arrival, small): instances x methods, mean over the
                              runs, with the tier mean and the standard deviation of the tier mean over the runs;
- seed_runs.tex               the runs themselves: seed, iterations, selected checkpoint and its validation mean,
                              wall-clock time;
- seed_mask_switch.tex        only when scripts/run_14_mask_switch.py has been run: per FSHGRL run the greedy and
                              sampled fulfilment on the test configurations with the fluid mask on and off;
- seed_mask_summary.tex       the fluid mask in the runs of FSHGRL on one line per run: the pruned share and the
                              removed pairs in training and in the greedy evaluation and, for the runs of the
                              mask-switch diagnostic, the number of test configurations whose greedy episode changes
                              when the mask is switched off and the greedy and sampled fulfilment with the mask on
                              and off (``--`` for a run without that record).
"""
from __future__ import annotations

import re

import pandas as pd

from make_tables import (PAIRED_TIER, RESULT, _fmt, _instance_label, _sci, _tier_header, _write,  # noqa: E402
                         _write_csv)
from result.stats import ABLATION_METHODS, DRL_METHODS, METHOD_LABELS, RULE_METHODS, method_label  # noqa: E402

SEEDS = RESULT / "seeds"
ORDER = ["ours"] + list(ABLATION_METHODS) + list(DRL_METHODS) + list(RULE_METHODS)
EFFECT_LABELS = {
    "mask_with_features": "Mask, fluid features on (FSHGRL $-$ NM)",
    "mask_without_features": "Mask, fluid features off (NFe $-$ NF)",
    "features_with_mask": "Fluid features, mask on (FSHGRL $-$ NFe)",
    "features_without_mask": "Fluid features, mask off (NM $-$ NF)",
    "fluid_guidance": "Features and mask together (FSHGRL $-$ NF)",
    "interaction": "Interaction of features and mask",
}


def _read(name: str) -> pd.DataFrame | None:
    path = SEEDS / f"{name}.csv"
    if not path.exists():
        print(f"[SKIP] {path} missing")
        return None
    table = pd.read_csv(path)
    return table if not table.empty else None


def _runs(frame: pd.DataFrame, pattern: str = r"run(\d+)") -> list:
    """Run indices present as columns matching ``pattern`` (default ``run<k>``), ascending."""
    found = {int(m.group(1)) for m in (re.fullmatch(pattern, str(c)) for c in frame.columns) if m}
    return sorted(found)


def _ordered(methods) -> list:
    methods = list(methods)
    return [m for m in ORDER if m in methods] + sorted(set(methods) - set(ORDER))


def _signed(value, digits: int = 2) -> str:
    """Number with its sign; a negative value carries a mathematical minus, not a hyphen."""
    text = _fmt(value, digits)
    if text == "--":
        return text
    return f"$-${text.lstrip('-')}" if float(value) < 0 else f"+{text}"


def seed_replication(tier: str = PAIRED_TIER, reference: str = "ours") -> None:
    summary, paired = _read("seed_summary"), _read("seed_paired")
    if summary is None:
        return
    tier = tier if (summary["tier"] == tier).any() else summary["tier"].iloc[0]
    part = summary[(summary["tier"] == tier) & (summary["decode"] == "greedy")].set_index("method")
    runs = _runs(part)
    versus = paired.set_index("comparator") if paired is not None else pd.DataFrame()
    header = ["Method"] + [f"Seed {k}" for k in runs] + ["Mean", "SD", "$\\Delta$ (pp)", "Runs", "Pairings"]
    rows, flat = [], []
    for method in _ordered(part.index):
        row = part.loc[method]
        learned = row["kind"] == "learned"
        cells = [METHOD_LABELS.get(method, method)] + [_fmt(row[f"run{k}"]) if learned else "--" for k in runs]
        cells += [_fmt(row["mean"]), _fmt(row["std"]) if learned else "--"]
        record = {"method": method, "label": METHOD_LABELS.get(method, method), "kind": row["kind"],
                  **{f"run{k}": row[f"run{k}"] if learned else None for k in runs}, "mean": row["mean"],
                  "std": row["std"] if learned else None}
        if method != reference and method in versus.index:
            v = versus.loc[method]
            cells += [_signed(v["delta_mean_pp"]), f"{int(v['runs_positive'])}/{int(v['runs_compared'])}",
                      f"{int(v['pairings_positive'])}/{int(v['pairings'])}"]
            record.update({"delta_mean_pp": v["delta_mean_pp"], "runs_positive": int(v["runs_positive"]),
                           "runs_compared": int(v["runs_compared"]), "pairings_positive": int(v["pairings_positive"]),
                           "pairings": int(v["pairings"])})
        else:
            cells += ["--", "--", "--"]
        rows.append(cells)
        flat.append(record)
    _write("seed_replication", header, rows, align="l" + "r" * (len(header) - 1))
    _write_csv("seed_replication", pd.DataFrame(flat))


def seed_paired() -> None:
    table = _read("seed_paired")
    if table is None:
        return
    header = ["Comparator", "$n$", "W/T/L", "Mean $\\Delta$ (pp)", "$R^+$", "$R^-$", "$p$", "$p_{\\mathrm{Holm}}$"]
    rows = [[r["comparator_label"], int(r["n"]), f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}",
             _fmt(r["delta_mean_pp"], 2), _fmt(r["r_plus"], 1), _fmt(r["r_minus"], 1), _sci(r["p_value"]),
             _sci(r["p_holm"])] for _, r in table.iterrows()]
    _write("seed_paired", header, rows)
    _write_csv("seed_paired", table)


def seed_factorial(readouts=(("benchmark_greedy", "Test configurations, greedy decoding"),
                             ("training_window", "Training-pool window"))) -> None:
    table = _read("seed_factorial")
    if table is None:
        return
    runs = _runs(table, r"delta_run(\d+)_pp")
    present = [(key, title) for key, title in readouts if (table["readout"] == key).any()]
    if not present:                                   # another paired tier: take its greedy readout
        present = [(key, key.replace("_", " ")) for key in table["readout"].unique() if not key.endswith("_sampled")]
    width = len(runs) + 1
    top = " & " + " & ".join(f"\\multicolumn{{{width}}}{{c}}{{{title}}}" for _, title in present) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2 + i * width}-{1 + (i + 1) * width}}}" for i in range(len(present)))
    second = ["Effect (pp)"] + ([f"Seed {k}" for k in runs] + ["Mean"]) * len(present)
    rows = []
    for effect, label in EFFECT_LABELS.items():
        if not (table["effect"] == effect).any():
            continue
        cells = [label]
        for key, _ in present:
            hit = table[(table["readout"] == key) & (table["effect"] == effect)]
            if hit.empty:
                cells += ["--"] * width
            else:
                r = hit.iloc[0]
                cells += [_signed(r[f"delta_run{k}_pp"]) for k in runs] + [_signed(r["delta_mean_pp"])]
        rows.append(cells)
    path = _write("seed_factorial", second, rows, align="l" + "r" * (len(second) - 1))
    lines = path.read_text(encoding="utf-8").splitlines()         # insert the group header above the column names
    lines[2:2] = [top, rules]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_csv("seed_factorial", table)


def seed_training_window(reference: str = "ours") -> None:
    window, paired = _read("seed_training_window"), _read("seed_training_paired")
    if window is None:
        return
    runs = _runs(window)
    versus = paired.set_index("comparator") if paired is not None else pd.DataFrame()
    header = ["Method"] + [f"Seed {k}" for k in runs] + ["Mean", "SD", "$\\Delta$ (pp)", "Range of $\\Delta$ (pp)", "Runs"]
    rows, flat = [], []
    table = window.set_index("method")
    for method in _ordered(table.index):
        row = table.loc[method]
        cells = [METHOD_LABELS.get(method, method)] + [_fmt(row[f"run{k}"]) for k in runs] + [_fmt(row["mean"]), _fmt(row["std"])]
        record = {"method": method, "label": METHOD_LABELS.get(method, method),
                  **{f"run{k}": row[f"run{k}"] for k in runs}, "mean": row["mean"], "std": row["std"],
                  "window_first": int(row["window_first"]), "window_last": int(row["window_last"])}
        if method != reference and method in versus.index:
            v = versus.loc[method]
            cells += [_signed(v["delta_mean_pp"]), f"{_signed(v['pairing_min_pp'])} to {_signed(v['pairing_max_pp'])}",
                      f"{int(v['runs_positive'])}/{int(v['runs_compared'])}"]
            record.update({"delta_mean_pp": v["delta_mean_pp"], "pairing_min_pp": v["pairing_min_pp"],
                           "pairing_max_pp": v["pairing_max_pp"], "runs_positive": int(v["runs_positive"]),
                           "runs_compared": int(v["runs_compared"])})
        else:
            cells += ["--", "--", "--"]
        rows.append(cells)
        flat.append(record)
    _write("seed_training_window", header, rows, align="l" + "r" * (len(header) - 1))
    _write_csv("seed_training_window", pd.DataFrame(flat))


def seed_mask_statistics() -> None:
    table = _read("seed_mask_stats")
    if table is None:
        return
    header = ["Method", "Seed", "Pruned pairs in training (\\%, mean / max)", "Removed pairs per training episode",
              "Candidate pairs in evaluation (before / after)", "Pruned pairs in evaluation (\\%)",
              "Removed pairs per evaluation episode (mean / max)", "Evaluation episodes with a removal"]
    rows = []
    table = table.assign(order=table["method"].map({m: i for i, m in enumerate(ORDER)}),
                         run=table["run_id"].str.replace("run", "").astype(int)).sort_values(["order", "run"])
    for _, r in table.iterrows():
        rows.append([r["label"], int(r["run"]),
                     f"{_fmt(r.get('train_pruned_pct_mean'), 2)} / {_fmt(r.get('train_pruned_pct_max'), 2)}",
                     _fmt(r.get("train_removed_pairs_per_episode"), 1),
                     f"{_fmt(r.get('eval_pairs_before'), 3)} / {_fmt(r.get('eval_pairs_after'), 3)}",
                     _fmt(r.get("eval_pruned_pct"), 2),
                     f"{_fmt(r.get('eval_removed_pairs_per_episode'), 1)} / {_fmt(r.get('eval_removed_pairs_max'), 0)}",
                     f"{int(r['eval_episodes_with_removal'])} of {int(r['eval_episodes'])}"
                     if pd.notna(r.get("eval_episodes")) else "--"])
    _write("seed_mask_statistics", header, rows, align="lr" + "r" * (len(header) - 2))
    _write_csv("seed_mask_statistics", table.drop(columns=["order", "run"]))


def seed_per_instance(tier: str = PAIRED_TIER) -> None:
    table = _read("seed_per_instance")
    if table is None:
        return
    tier = tier if (table["tier"] == tier).any() else table["tier"].iloc[0]
    part = table[(table["tier"] == tier) & (table["kind"] == "learned")]
    if part.empty:
        return
    pivot = part.pivot_table(index=["ddt", "scale"], columns="method", values="mean")
    methods = _ordered(pivot.columns)
    header = ["Configuration (DDT, S)"] + [METHOD_LABELS.get(m, m) for m in methods]
    rows = [[f"({int(ddt)}, {int(scale)})"] + [_fmt(row.get(m)) for m in methods] for (ddt, scale), row in pivot.iterrows()]
    rows.append(["Mean"] + [_fmt(pivot[m].mean()) for m in methods])
    _write("seed_per_instance", header, rows)
    _write_csv("seed_per_instance", pivot.reindex(columns=methods).reset_index())


def seed_generalization_tables(exclude: tuple = (PAIRED_TIER,)) -> None:
    table, summary = _read("seed_per_instance"), _read("seed_summary")
    if table is None:
        return
    for tier, part in table.groupby("tier", sort=True):
        if tier in exclude:
            continue
        pivot = part.pivot_table(index="instance_id", columns="method", values="mean")
        methods = _ordered(pivot.columns)
        pivot = pivot.reindex(columns=methods)
        header = [_tier_header(pivot.index)] + [method_label(m) for m in methods]
        rows = [[_instance_label(instance, tier)] + [_fmt(row.get(m)) for m in methods] for instance, row in pivot.iterrows()]
        rows.append(["Mean"] + [_fmt(pivot[m].mean()) for m in methods])
        if summary is not None:
            spread = summary[(summary["tier"] == tier) & (summary["decode"] == "greedy")].set_index("method")["std"]
            rows.append(["SD of the mean over the runs"] + [_fmt(spread.get(m)) if pd.notna(spread.get(m)) else "--" for m in methods])
        _write(f"seed_generalization_{tier}", header, rows)
        _write_csv(f"seed_generalization_{tier}", pivot.reset_index())


def seed_runs() -> None:
    table = _read("runs")
    if table is None:
        return
    table = table[table["present"].astype(str).str.lower() == "true"]
    if table.empty:
        return
    table = table.assign(order=table["method"].map({m: i for i, m in enumerate(ORDER)})).sort_values(["order", "run_id"])
    header = ["Method", "Seed", "Iterations", "Selected iteration", "Validation mean of the selected checkpoint",
              "Wall-clock (h)"]
    rows = [[METHOD_LABELS.get(r["method"], r["method"]), int(r["seed"]) if pd.notna(r["seed"]) else "--",
             int(r["iterations"]) if pd.notna(r["iterations"]) else "--",
             int(r["best_val_iteration"]) if pd.notna(r["best_val_iteration"]) else "--",
             _fmt(r["best_val_fulfillment"]), _fmt(r["wall_clock_h"], 1)] for _, r in table.iterrows()]
    _write("seed_runs", header, rows, align="lrrrrr")
    _write_csv("seed_runs", table.drop(columns=["order"]))


def seed_mask_switch() -> None:
    """Optional (scripts/run_14_mask_switch.py): per FSHGRL run the evaluation with the fluid mask on and off."""
    path = SEEDS / "mask_switch.csv"
    if not path.exists():
        return                                         # the diagnostic has not been run
    table = pd.read_csv(path)
    total = table[table["instance_id"] == "all"]
    if total.empty:
        return
    header = ["Seed", "Configurations", "Greedy episodes unchanged", "Greedy $\\eta$ (mask on / off)",
              "Sampled $\\eta$ (mask on / off)", "Removed pairs per episode (mask on)"]
    rows = [[int(str(r["run_id"]).replace("run", "")), int(r["n_instances"]), f"{int(r['same_greedy'])} of {int(r['n_instances'])}",
             f"{_fmt(r['eta_on'])} / {_fmt(r['eta_off'])}", f"{_fmt(r['sampled_on'])} / {_fmt(r['sampled_off'])}",
             _fmt(r["removed_pairs_on"], 1)] for _, r in total.iterrows()]
    _write("seed_mask_switch", header, rows, align="rrrrrr")
    _write_csv("seed_mask_switch", table)


def seed_mask_summary(method: str = "ours") -> None:
    """The fluid mask in the runs of ``method``, one column per run: the statistics of the mask in training and in
    the greedy evaluation and, where recorded, the outcome of switching the mask off (``--`` otherwise)."""
    stats = _read("seed_mask_stats")
    if stats is None:
        return
    stats = stats[stats["method"] == method]
    if stats.empty:
        return
    switch_path = SEEDS / "mask_switch.csv"
    switch = pd.read_csv(switch_path) if switch_path.exists() else pd.DataFrame(columns=["run_id", "instance_id"])
    totals = switch[switch["instance_id"] == "all"].set_index("run_id")
    stats = stats.assign(run=stats["run_id"].str.replace("run", "").astype(int)).sort_values("run")
    episodes = int(stats["eval_episodes"].dropna().iloc[0]) if stats["eval_episodes"].notna().any() else 0
    columns, flat = [], []
    for _, r in stats.iterrows():
        total = totals.loc[r["run_id"]] if r["run_id"] in totals.index else None
        changed = None if total is None else int(total["n_instances"]) - int(total["same_greedy"])
        columns.append([
            f"{_fmt(r.get('train_pruned_pct_mean'), 2)} / {_fmt(r.get('train_pruned_pct_max'), 2)}",
            _fmt(r.get("train_removed_pairs_per_episode"), 1), _fmt(r.get("eval_pruned_pct"), 2),
            f"{_fmt(r.get('eval_removed_pairs_per_episode'), 1)} / {_fmt(r.get('eval_removed_pairs_max'), 0)}",
            f"{int(r['eval_episodes_with_removal'])} of {int(r['eval_episodes'])}",
            "--" if total is None else f"{changed} of {int(total['n_instances'])}",
            "--" if total is None else f"{_fmt(total['eta_on'])} / {_fmt(total['eta_off'])}",
            "--" if total is None else f"{_fmt(total['sampled_on'])} / {_fmt(total['sampled_off'])}"])
        flat.append({"method": method, "run_id": r["run_id"], "train_pruned_pct_mean": r.get("train_pruned_pct_mean"),
                     "train_pruned_pct_max": r.get("train_pruned_pct_max"),
                     "train_removed_pairs_per_episode": r.get("train_removed_pairs_per_episode"),
                     "eval_pruned_pct": r.get("eval_pruned_pct"),
                     "eval_removed_pairs_per_episode": r.get("eval_removed_pairs_per_episode"),
                     "eval_removed_pairs_max": r.get("eval_removed_pairs_max"),
                     "eval_episodes_with_removal": r.get("eval_episodes_with_removal"), "eval_episodes": r.get("eval_episodes"),
                     "changed_greedy_mask_off": changed,
                     "eta_on": None if total is None else total["eta_on"], "eta_off": None if total is None else total["eta_off"],
                     "sampled_on": None if total is None else total["sampled_on"],
                     "sampled_off": None if total is None else total["sampled_off"]})
    quantities = ["Pruned pairs (\\%, mean / max over the iterations)", "Removed pairs per episode",
                  "Pruned pairs (\\%)", "Removed pairs per episode (mean / max)", "Configurations with a removal",
                  "Configurations with a changed greedy episode", "Greedy $\\eta$ (mask on / off)",
                  "Sampled $\\eta$ (mask on / off)"]
    groups = {0: "Training", 2: f"Greedy evaluation on the {episodes} test configurations",
              5: "Mask switched off at evaluation time"}
    width = len(columns) + 1
    rows = []
    for index, quantity in enumerate(quantities):
        if index in groups:
            rows.append([f"\\multicolumn{{{width}}}{{l}}{{{groups[index]}}}"])
        rows.append([f"\\quad {quantity}"] + [column[index] for column in columns])
    header = ["Quantity"] + [f"Seed {int(r)}" for r in stats["run"]]
    _write("seed_mask_summary", header, rows, align="l" + "r" * len(columns))
    _write_csv("seed_mask_summary", pd.DataFrame(flat))


def main() -> None:
    seed_replication()
    seed_paired()
    seed_factorial()
    seed_training_window()
    seed_mask_statistics()
    seed_per_instance()
    seed_generalization_tables()
    seed_runs()
    seed_mask_switch()
    seed_mask_summary()


if __name__ == "__main__":
    main()

"""Publication-style figures from the CSV contract (new code).

The former seaborn scripts (``agent/boxplot.py``, ``violinplot.py``, ``pointplot_*.py``, ``train_curve.py``)
read CSV files that no longer exist and used absolute paths; their figure types are re-implemented here on
``curve.csv`` / ``eval_results.csv`` / the aggregate tables of ``result/aggregate.py``. The style follows the
scifig contract of the paper skills (Okabe-Ito colour-blind-safe palette, Times, closed axes frame, mm-based
sizes, PDF + 300 dpi PNG); ``plot_training_trace`` keeps the raw-trace-plus-moving-average look of the
former ``train_curve.py``. All functions return the figure and write ``<stem>.pdf`` and ``<stem>.png`` when
``out_stem`` is given.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MM = 1 / 25.4
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermilion": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "gray": "#6E6E6E", "black": "#000000"}
CYCLE = [(OI["blue"], "-", "o"), (OI["vermilion"], "--", "s"), (OI["green"], ":", "^"),
         (OI["orange"], "-.", "D"), (OI["purple"], (0, (4, 1.5)), "x"), (OI["gray"], (0, (1, 1)), "+"),
         (OI["sky"], (0, (3, 1, 1, 1)), "v"), (OI["yellow"], (0, (5, 1)), "P")]
# One style per method, shared by every figure: colour, linestyle, marker. The proposed method is
# always the blue solid circle; its ablations, the learned comparators and the rules keep their own entries.
METHOD_STYLE = {
    "ours": (OI["blue"], "-", "o"),
    "nfe": (OI["orange"], "--", "s"),
    "nm": (OI["green"], ":", "^"),
    "nf": (OI["vermilion"], "-.", "D"),
    "ng": (OI["purple"], (0, (4, 1.5)), "x"),
    "na": (OI["sky"], (0, (3, 1, 1, 1)), "v"),
    "hsddqn": (OI["gray"], (0, (1, 1)), "+"),
    "hgnn_ppo": (OI["black"], (0, (5, 1)), "P"),
    "fifo": (OI["orange"], "--", "s"),
    "mor": (OI["green"], ":", "^"),
    "mwkr": (OI["vermilion"], "-.", "D"),
    "random": (OI["purple"], (0, (4, 1.5)), "x"),
    "rrc": (OI["sky"], (0, (3, 1, 1, 1)), "v"),
}
RULE_LIKE = {"fifo", "mor", "mwkr", "random", "rrc"}       # drawn with hollow markers in scatter plots
# One style per training run where the runs of one method share an axis: colour, line style and marker. The
# three colours pass the colour-vision checks pairwise, and line style and marker repeat the identity.
# RUN_MARKER_SIZE gives the three marker shapes the same visual weight.
RUN_STYLE = [(OI["blue"], "-", "o"), (OI["vermilion"], (0, (4.5, 1.6)), "s"),
             (OI["green"], (0, (4.5, 1.4, 1.1, 1.4)), "^")]
RUN_MARKER_SIZE = {"o": 5.0, "s": 4.6, "^": 5.6}
# Neutral tones of the figures in which one method is the subject and the row label or the panel title names the
# others: CONTEXT for the compared learned method, MUTED for the rules. Both keep a colour difference of at
# least 15 (OKLab x 100) to the blue of the proposed method and a contrast of at least 3:1 on white.
CONTEXT, MUTED = "#4D4D4D", "#8C8C8C"


def use_scifig(width_mm: float = 84, height_mm: float = 52) -> None:
    """Single-column default 84 x 52 mm; pass width_mm=181 for a double-column figure."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7, "legend.frameon": False,
        "axes.linewidth": 0.5, "lines.linewidth": 0.9, "lines.markersize": 2.6,
        "axes.spines.top": True, "axes.spines.right": True, "axes.spines.left": True, "axes.spines.bottom": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.grid": True, "grid.color": "#BFBFBF", "grid.linewidth": 0.3,
        "figure.figsize": (width_mm * MM, height_mm * MM),
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, stem) -> list:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    return [stem.with_suffix(".pdf"), stem.with_suffix(".png")]


def _style(index: int):
    return CYCLE[index % len(CYCLE)]


def style_of(method: str | None, index: int = 0):
    """``(colour, linestyle, marker)`` of ``method`` from METHOD_STYLE, else the positional CYCLE entry."""
    if method in METHOD_STYLE:
        return METHOD_STYLE[method]
    return _style(index)


def smooth(series: pd.Series, window: int = 31) -> pd.Series:
    return series.rolling(window=window, center=True, min_periods=max(3, window // 4)).mean()


# ------------------------------------------------------------------ curves

def aggregate_curves(run_dirs: Sequence, key: str = "obj", instance_id: str | None = None,
                     filename: str = "curve.csv") -> pd.DataFrame:
    """Several runs' curve.csv -> (epoch, mean, std, n_instances, n_runs): per run the mean over the fixed
    instances per epoch, then mean / std over runs (std NaN for one run). Never reads log.csv."""
    per_run, n_instances = [], 0
    for index, run_dir in enumerate(run_dirs):
        curve = pd.read_csv(Path(run_dir) / filename)
        if instance_id is not None:
            curve = curve[curve["instance_id"] == instance_id]
        series = curve.groupby("epoch")[key].mean()
        series.name = f"run{index}"
        per_run.append(series)
        n_instances = max(n_instances, curve["instance_id"].nunique())
    matrix = pd.concat(per_run, axis=1)
    return pd.DataFrame({"epoch": matrix.index, "mean": matrix.mean(axis=1).values,
                         "std": matrix.std(axis=1, ddof=1).values if matrix.shape[1] > 1 else np.nan,
                         "n_instances": n_instances, "n_runs": matrix.shape[1]})


def plot_convergence(series: Sequence, out_stem=None, ylabel: str = "Objective (1 - fulfillment)",
                     reference: float | None = None, width_mm: float = 84, height_mm: float = 52):
    """``series``: [(conv DataFrame, label), ...]; mean line with +-1 std band; optional reference line."""
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    for index, (conv, label) in enumerate(series):
        colour, linestyle, _ = _style(index)
        ax.plot(conv["epoch"], conv["mean"], color=colour, ls=linestyle, label=label)
        if conv["std"].notna().any():
            ax.fill_between(conv["epoch"], conv["mean"] - conv["std"].fillna(0), conv["mean"] + conv["std"].fillna(0),
                            color=colour, alpha=0.18, lw=0)
    if reference is not None and not (isinstance(reference, float) and math.isnan(reference)):
        ax.axhline(reference, color=OI["gray"], ls="--", lw=0.6, label="Reference (best rule)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_training_trace(csv_path, out_stem=None, column: str = "fulfillment_rate_mean", x_column: str = "iteration",
                        smooth_window: int = 31, title: str | None = None, percent: bool = True,
                        width_mm: float = 84, height_mm: float = 56, instance_id: str | None = None):
    """Raw per-iteration trace and its moving average (the look of the former train_curve.py). Reads
    train_metrics.csv (sampled training rate), curve.csv (pass column='obj', x_column='epoch') or val_curve.csv
    (pass column='fulfillment_rate' and the ``instance_id`` to keep; generalisation paradigm)."""
    frame = pd.read_csv(csv_path)
    if instance_id is not None and "instance_id" in frame.columns:
        frame = frame[frame["instance_id"] == instance_id]
    if frame.empty:
        raise ValueError(f"{csv_path}: no rows" + (f" for instance {instance_id}" if instance_id else ""))
    frame = frame.sort_values(x_column)
    x = frame[x_column]
    y = frame[column].astype(float)
    if column == "obj":
        y = 1.0 - y
    if percent:
        y = y * 100.0
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    ax.plot(x, y, color=OI["sky"], lw=0.7, alpha=0.5, label="Fulfillment rate")
    ax.plot(x, smooth(y, smooth_window), color=OI["vermilion"], lw=1.1, label=f"Moving average ({smooth_window})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fulfillment rate (%)" if percent else "Fulfillment rate")
    if title:
        ax.set_title(title, fontsize=8)
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.legend(loc="lower right")
    if out_stem:
        save(fig, out_stem)
    return fig


# --------------------------------------------------------------- comparisons

def plot_paired_gains(advantage: pd.DataFrame, comparators: Sequence[str], out_stem=None, labels: dict | None = None,
                      width_mm: float = 84, height_mm: float = 56, annotations: dict | None = None):
    """Paired percentage-point differences (reference - comparator) per configuration, one column per
    comparator, dashed line at the mean (the paper's ablation_paired_gains figure). ``annotations`` maps a
    comparator to a short text (e.g. the win/tie/loss record and the adjusted p value) printed above its column."""
    labels = labels or {}
    annotations = annotations or {}
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)
    top = 0.0
    for index, comparator in enumerate(comparators):
        colour, _, marker = style_of(comparator, index)
        values = advantage[comparator].astype(float).values
        jitter = rng.uniform(-0.12, 0.12, size=values.size)
        if marker in ("x", "+"):
            ax.scatter(np.full(values.size, index) + jitter, values, s=9, color=colour, marker=marker, alpha=0.85)
        else:
            ax.scatter(np.full(values.size, index) + jitter, values, s=9, color=colour, marker=marker, alpha=0.85,
                       edgecolor="none")
        ax.hlines(values.mean(), index - 0.3, index + 0.3, color=colour, ls="--", lw=0.9)
        top = max(top, float(np.nanmax(values)))
    ax.axhline(0.0, color="black", lw=0.5)
    ax.set_xticks(range(len(comparators)), [labels.get(c, c) for c in comparators])
    ax.set_ylabel("Fulfillment difference (pp)")
    if annotations:
        ax.margins(y=0.25)
        low, high = ax.get_ylim()
        for index, comparator in enumerate(comparators):
            text = annotations.get(comparator)
            if text:
                ax.text(index, high - 0.02 * (high - low), text, ha="center", va="top", fontsize=7)
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_decision_time(frame: pd.DataFrame, method: str = "ours", column: str = "decision_time_ms", out_stem=None,
                       width_mm: float = 181, height_mm: float = 55, ylabel: str = "Decision time per step (s)"):
    """Two panels: decision time versus DDT (one line per order count S) and versus S (one line per DDT),
    the former pointplot_DDTS.py / pointplot_S.py; values are run means per configuration in seconds
    (``decision_time_ms`` = per decision, ``infer_time_ms`` = per episode)."""
    data = frame[frame["method"] == method].copy()
    data[column] = pd.to_numeric(data[column], errors="coerce") / 1000.0
    table = data.groupby(["ddt", "scale"])[column].mean().reset_index()
    use_scifig(width_mm, height_mm)
    fig, axes = plt.subplots(1, 2)
    for index, (scale, group) in enumerate(table.groupby("scale")):
        colour, linestyle, marker = _style(index)
        axes[0].plot(group["ddt"], group[column], color=colour, ls=linestyle, marker=marker, label=f"S = {int(scale)}")
    axes[0].set_xlabel("DDT")
    axes[0].set_ylabel(ylabel)
    axes[0].set_xticks(sorted(table["ddt"].unique()))
    axes[0].legend()
    for index, (ddt, group) in enumerate(table.groupby("ddt")):
        colour, linestyle, marker = _style(index)
        axes[1].plot(group["scale"], group[column], color=colour, ls=linestyle, marker=marker, label=f"DDT = {int(ddt)}")
    axes[1].set_xlabel("S (orders)")
    axes[1].set_xticks(sorted(table["scale"].unique()))
    axes[1].legend()
    fig.tight_layout()
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_quality_time_tradeoff(frame: pd.DataFrame, panels: Sequence, out_stem=None, labels: dict | None = None,
                               time_column: str = "decision_time_ms", width_mm: float = 181, height_mm: float = 55,
                               xlabel: str | None = None, log_x: bool = False, unit: str = "s",
                               label_fontsize: float = 6, offsets: dict | None = None, annotate: bool = True,
                               legend: str | None = None):
    """Mean fulfillment versus mean decision time, one marker per method; ``panels`` = [(title, methods), ...].
    ``unit`` is "s" or "ms"; ``log_x`` draws a logarithmic time axis (rules at 0.6 ms and policies at 10-15 ms
    on one panel); rule methods use hollow markers; ``offsets`` moves a method's label by (dx, dy) points.
    ``annotate=False`` leaves the method labels out and ``legend`` = "right" (outside the axes) or a matplotlib
    location draws a legend instead, so that no label crosses the frame."""
    labels = labels or {}
    offsets = offsets or {}
    scale = 1.0 if unit == "ms" else 1.0 / 1000.0
    xlabel = xlabel or f"Mean decision time per step ({unit})"
    use_scifig(width_mm, height_mm)
    fig, axes = plt.subplots(1, len(panels), squeeze=False)
    for axis, (title, methods) in zip(axes[0], panels):
        for index, method in enumerate(methods):
            sub = frame[frame["method"] == method]
            if sub.empty:
                continue
            colour, _, marker = style_of(method, index)
            time_value = pd.to_numeric(sub[time_column], errors="coerce").mean() * scale
            rate = pd.to_numeric(sub["fulfillment_rate"], errors="coerce").mean() * 100.0
            size = 28 if method == "ours" else 20
            if marker in ("x", "+"):                                   # unfilled markers take a single colour
                axis.scatter([time_value], [rate], s=size, color=colour, marker=marker, linewidths=0.9,
                             label=labels.get(method, method), zorder=3)
            else:
                hollow = method in RULE_LIKE
                axis.scatter([time_value], [rate], s=size, facecolors="none" if hollow else colour,
                             edgecolors=colour, marker=marker, linewidths=0.8, label=labels.get(method, method), zorder=3)
            if annotate:
                dx, dy = offsets.get(method, (3, 3))
                axis.annotate(labels.get(method, method), (time_value, rate), textcoords="offset points",
                              xytext=(dx, dy), fontsize=label_fontsize)
        if log_x:
            axis.set_xscale("log")
        axis.margins(x=0.12, y=0.12)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Mean fulfillment rate (%)")
        if title:
            axis.set_title(title, fontsize=8)
        if legend == "right":
            axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=label_fontsize,
                        handletextpad=0.4, borderaxespad=0.0, labelspacing=0.45)
        elif legend:
            axis.legend(loc=legend, fontsize=label_fontsize)
    fig.tight_layout()
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_advantage_heatmap(advantage: pd.DataFrame, methods: Sequence[str], out_stem=None, labels: dict | None = None,
                           width_mm: float = 181, height_mm: float = 70, mean_column: bool = False,
                           fontsize: float = 5):
    """Configurations x methods matrix of percentage-point differences with a common diverging scale;
    ``mean_column`` appends the row means as a last column, ``fontsize`` sets the tick and cell text size."""
    labels = labels or {}
    present = [m for m in methods if m in advantage.columns]
    matrix = advantage[present].astype(float).values
    rows = [f"({int(r.ddt)}, {int(r.scale)})" for r in advantage.itertuples()]
    if mean_column and matrix.size:
        matrix = np.vstack([matrix, np.nanmean(matrix, axis=0, keepdims=True)])
        rows = rows + ["Mean"]
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    limit = float(np.nanmax(np.abs(matrix))) if matrix.size else 1.0
    image = ax.imshow(matrix.T, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    fig.colorbar(image, ax=ax, label="Advantage (pp)", fraction=0.03, pad=0.02)
    ax.set_xticks(range(len(rows)), rows, rotation=60, ha="right", fontsize=fontsize + 1)
    ax.set_yticks(range(len(present)), [labels.get(m, m) for m in present], fontsize=fontsize + 1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if not math.isnan(value):
                shown = round(float(value), 1) + 0.0                # a rounding residue must not print as -0.0
                ax.text(i, j, f"{shown:.1f}", ha="center", va="center", fontsize=fontsize,
                        color="white" if abs(value) > 0.6 * limit else "black")
    if mean_column and matrix.size:
        ax.axvline(len(rows) - 1.5, color="black", lw=0.6)
    ax.grid(False)
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_validation_panels(val_curve_csv, conv_series: Sequence, out_stem=None,
                           instances: Sequence[str] = ("DDT500_num50", "DDT1200_num100"), checkpoint: int | None = None,
                           smooth_window: int = 9, width_mm: float = 181, height_mm: float = 55,
                           labels: dict | None = None, instance_labels: dict | None = None,
                           y_margin: float | None = 0.06):
    """The paper's Fig. 7: one panel per validation instance with the validation fulfillment of the proposed
    policy (raw trace from val_curve.csv and its centred moving average; the selected checkpoint marked with an
    open circle and its value) and, when ``conv_series`` = [(frame, method_id), ...] is not empty, a last panel
    with the moving average of the validation fulfillment (1 - ``mean`` of a conv_<method>.csv frame) of those
    methods. ``y_margin`` pads the y-axis of every instance panel by this fraction of the panel's own value range
    (None keeps the fixed range 0-1). The panel letter and the instance label form the panel title and the legend
    of the instance panels sits below the figure, so no legend covers a curve."""
    labels = labels or {}
    instance_labels = instance_labels or {}
    frame = pd.read_csv(val_curve_csv)
    use_scifig(width_mm, height_mm)
    n_panels = len(instances) + (1 if conv_series else 0)
    fig, axes = plt.subplots(1, n_panels, squeeze=False)
    axes = axes[0]
    for axis, instance in zip(axes, instances):
        part = frame[frame["instance_id"] == instance].sort_values("epoch")
        if part.empty:
            raise ValueError(f"{val_curve_csv}: no rows for instance {instance}")
        x = part["epoch"].astype(float).values
        y = part["fulfillment_rate"].astype(float).values
        axis.plot(x, y, color=OI["sky"], lw=0.7, alpha=0.6, label="Validation fulfillment")
        axis.plot(x, smooth(pd.Series(y), smooth_window).values, color=OI["vermilion"], lw=1.1,
                  label=f"Moving average ({smooth_window})")
        if checkpoint is not None:
            hit = part[part["epoch"] == checkpoint]
            if not hit.empty:
                value = float(hit["fulfillment_rate"].iloc[0])
                axis.scatter([checkpoint], [value], s=26, facecolors="none", edgecolors="black", linewidths=0.8,
                             zorder=4, label=f"Selected checkpoint ({checkpoint})")
                axis.annotate(f"{value:.2f}", (checkpoint, value), textcoords="offset points", xytext=(-14, 6),
                              fontsize=7)
        axis.set_xlabel("Iteration")
        axis.set_xlim(float(x.min()), float(x.max()))
        if y_margin is None:
            axis.set_ylim(0.0, 1.0)
        else:
            pad = max(float(y.max() - y.min()), 1e-6) * y_margin
            axis.set_ylim(float(y.min()) - pad, float(y.max()) + 2.5 * pad)      # room for the checkpoint value
    axes[0].set_ylabel("Fulfillment rate")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handletextpad=0.5)
    if conv_series:
        axis = axes[-1]
        for index, (conv, method) in enumerate(conv_series):
            colour, linestyle, _ = style_of(method, index)
            values = 1.0 - conv["mean"].astype(float)
            axis.plot(conv["epoch"], smooth(values.reset_index(drop=True), smooth_window).values, color=colour,
                      ls=linestyle, lw=1.0, label=labels.get(method, method))
        axis.set_xlabel("Iteration")
        axis.set_ylim(0.0, 1.0)
        axis.legend(loc="upper left")
    for letter, axis, instance in zip("abc", axes, list(instances) + [None]):
        label = instance_labels.get(instance, instance) if instance else ""
        axis.set_title(f"({letter}) {label}".rstrip(), loc="left", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.1, 1.0, 1.0))
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_validation_runs(run_curves: Sequence, out_stem=None,
                         instances: Sequence[str] = ("DDT500_num50", "DDT1200_num100"),
                         checkpoints: Sequence | None = None, run_labels: Sequence[str] | None = None,
                         smooth_window: int = 9, width_mm: float = 181, height_mm: float = 62,
                         instance_labels: dict | None = None, y_margin: float = 0.06, raw: bool = True):
    """The validation figure for several training runs: one panel per validation instance with the runs overlaid.
    Every run keeps one entry of RUN_STYLE in both panels: the centred moving average of its validation fulfillment
    is the line of the run (colour and line style), the single validations are a thin light trace in the same
    colour (``raw=False`` leaves them out) and the checkpoint selected in the run is a filled marker with a white
    ring at the value that validation gave on the instance of the panel. ``run_curves`` holds one val_curve frame
    or CSV path per run, ``checkpoints`` the selected iteration of each run (None for a run without one) and
    ``run_labels`` the names of the runs. The legend sits below the panels and names every run with its selected
    iteration, so no text lies on a curve."""
    from matplotlib.lines import Line2D

    frames = [c if isinstance(c, pd.DataFrame) else pd.read_csv(c) for c in run_curves]
    if not frames:
        raise ValueError("plot_validation_runs needs the validation curve of at least one run")
    if len(frames) > len(RUN_STYLE):
        raise ValueError(f"plot_validation_runs overlays at most {len(RUN_STYLE)} runs, got {len(frames)}")
    checkpoints = list(checkpoints) if checkpoints is not None else [None] * len(frames)
    run_labels = list(run_labels) if run_labels is not None else [f"Run {i + 1}" for i in range(len(frames))]
    instance_labels = instance_labels or {}
    use_scifig(width_mm, height_mm)
    fig, axes = plt.subplots(1, len(instances), squeeze=False)
    axes = axes[0]
    for letter, axis, instance in zip("abcdefgh", axes, instances):
        low, high = [], []
        for (colour, linestyle, marker), frame, checkpoint, run_label in zip(RUN_STYLE, frames, checkpoints, run_labels):
            part = frame[frame["instance_id"] == instance].sort_values("epoch")
            if part.empty:
                raise ValueError(f"{run_label}: no validation rows for instance {instance}")
            x = part["epoch"].astype(float).values
            y = part["fulfillment_rate"].astype(float).values
            if raw:
                axis.plot(x, y, color=colour, lw=0.4, alpha=0.26, zorder=1)
            axis.plot(x, smooth(pd.Series(y), smooth_window).values, color=colour, ls=linestyle, lw=1.25, zorder=2)
            hit = part[part["epoch"] == checkpoint] if checkpoint is not None else part.iloc[:0]
            if not hit.empty:
                axis.plot([float(checkpoint)], [float(hit["fulfillment_rate"].iloc[0])], ls="", marker=marker,
                          markersize=RUN_MARKER_SIZE[marker], markerfacecolor=colour, markeredgecolor="white",
                          markeredgewidth=0.8, zorder=4)
            low.append((float(x.min()), float(y.min())))
            high.append((float(x.max()), float(y.max())))
        x_min, x_max = min(v[0] for v in low), max(v[0] for v in high)
        y_min, y_max = min(v[1] for v in low), max(v[1] for v in high)
        x_pad, y_pad = 0.015 * max(x_max - x_min, 1e-6), y_margin * max(y_max - y_min, 1e-6)
        axis.set_xlim(x_min - x_pad, x_max + x_pad)                 # a marker at the last validation stays whole
        axis.set_ylim(y_min - y_pad, y_max + y_pad)
        axis.set_xlabel("Iteration")
        axis.set_title(f"({letter}) {instance_labels.get(instance, instance)}", loc="left", fontsize=8)
    axes[0].set_ylabel("Validation fulfillment rate")
    handles = []
    for (colour, linestyle, marker), checkpoint, run_label in zip(RUN_STYLE, checkpoints, run_labels):
        selected = checkpoint is not None
        handles.append(Line2D([], [], color=colour, ls=linestyle, lw=1.25, marker=marker if selected else None,
                              markersize=RUN_MARKER_SIZE[marker], markerfacecolor=colour, markeredgecolor="white",
                              markeredgewidth=0.8,
                              label=f"{run_label} (selected iteration {int(checkpoint)})" if selected else run_label))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=2.2, handlelength=3.4, handletextpad=0.6)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0), w_pad=1.6)
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_decision_time_methods(frame: pd.DataFrame, methods: Sequence[str], out_stem=None, labels: dict | None = None,
                               column: str = "decision_time_ms", width_mm: float = 181, height_mm: float = 58,
                               ymax: float | None = None):
    """Decision time per step in milliseconds for several methods: (a) versus DDT (mean over S), (b) versus S
    (mean over DDT); the y axis starts at zero so that the spread between configurations is read at its true size
    and ends a quarter above the largest plotted value. The legend sits below the axes, so it covers no curve."""
    labels = labels or {}
    use_scifig(width_mm, height_mm)
    fig, axes = plt.subplots(1, 2)
    top = 0.0
    for index, method in enumerate(methods):
        data = frame[frame["method"] == method].copy()
        if data.empty:
            continue
        data[column] = pd.to_numeric(data[column], errors="coerce")
        colour, linestyle, marker = style_of(method, index)
        by_ddt = data.groupby("ddt")[column].mean()
        by_scale = data.groupby("scale")[column].mean()
        axes[0].plot(by_ddt.index, by_ddt.values, color=colour, ls=linestyle, marker=marker, label=labels.get(method, method))
        axes[1].plot(by_scale.index, by_scale.values, color=colour, ls=linestyle, marker=marker, label=labels.get(method, method))
        top = max(top, float(np.nanmax(by_ddt.values)), float(np.nanmax(by_scale.values)))
    axes[0].set_xlabel("DDT")
    axes[0].set_ylabel("Decision time per step (ms)")
    axes[0].set_xticks(sorted(frame["ddt"].unique()))
    axes[1].set_xlabel("S (orders)")
    axes[1].set_xticks(sorted(frame["scale"].unique()))
    limit = ymax if ymax is not None else 1.25 * top
    for letter, axis in zip("ab", axes):
        axis.set_ylim(0.0, limit)
        axis.text(-0.08, 1.03, f"({letter})", transform=axis.transAxes, ha="right", va="bottom", fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=max(1, len(handles)), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.6, handletextpad=0.5)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_sensitivity(table: pd.DataFrame, out_stem=None, width_mm: float = 84, height_mm: float = 52):
    """Mask-threshold sensitivity (the paper's Section 5.8 figure): greedy and sampled fulfillment on the left axis
    and the share of pruned candidate pairs on the right axis against the threshold categories of
    ``table`` (columns threshold, greedy_eta, sampled_eta, pruned_pct)."""
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    x = np.arange(len(table))
    ticks = [str(v) for v in table["threshold"]]
    ax.plot(x, table["greedy_eta"].astype(float), color=OI["blue"], ls="-", marker="o", label="Greedy decoding")
    ax.plot(x, table["sampled_eta"].astype(float), color=OI["vermilion"], ls="--", marker="s", label="Sampled decoding (10 episodes)")
    ax.set_xticks(x, ticks)
    ax.set_xlabel(r"Mask threshold $\varepsilon_f$")
    ax.set_ylabel("Fulfillment rate")
    low = float(min(table["greedy_eta"].min(), table["sampled_eta"].min()))
    high = float(max(table["greedy_eta"].max(), table["sampled_eta"].max()))
    ax.set_ylim(low - 0.02, high + 0.11)                     # headroom: the legend sits above the greedy line
    twin = ax.twinx()
    twin.plot(x, table["pruned_pct"].astype(float), color=OI["gray"], ls=":", marker="^", label="Pruned pairs")
    twin.set_ylabel("Pruned candidate pairs (%)")
    twin.set_ylim(0.0, max(1.0, float(table["pruned_pct"].max()) * 2.0))
    twin.grid(False)
    handles, names = ax.get_legend_handles_labels()
    handles2, names2 = twin.get_legend_handles_labels()
    ax.legend(handles + handles2, names + names2, loc="upper left")
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_method_boxplot(frame: pd.DataFrame, methods: Sequence[str], metric: str = "fulfillment_rate", out_stem=None,
                        labels: dict | None = None, ylabel: str = "Fulfillment rate", width_mm: float = 84,
                        height_mm: float = 52):
    """One box per method over the per-instance run means (the former boxplot.py)."""
    labels = labels or {}
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    series = []
    for method in methods:
        sub = frame[frame["method"] == method]
        values = pd.to_numeric(sub[metric], errors="coerce").groupby(sub["instance_id"]).mean().dropna().values
        series.append(values)
    boxes = ax.boxplot(series, widths=0.5, patch_artist=True, medianprops=dict(color="black", lw=0.8))
    for index, patch in enumerate(boxes["boxes"]):
        colour, _, _ = _style(index)
        patch.set(facecolor=colour + "33", edgecolor=colour, lw=0.8)
    ax.set_xticks(range(1, len(methods) + 1), [labels.get(m, m) for m in methods])
    ax.set_ylabel(ylabel)
    if out_stem:
        save(fig, out_stem)
    return fig


# ------------------------------------------------------------ seed replication

def _run_columns(frame: pd.DataFrame) -> list:
    return sorted((c for c in frame.columns if re.fullmatch(r"run\d+", str(c))), key=lambda c: int(c[3:]))


def plot_seed_dots(summary: pd.DataFrame, out_stem=None, reference: str = "ours", labels: dict | None = None,
                   width_mm: float = 120, height_mm: float | None = None, xlabel: str = "Mean fulfillment rate"):
    """Run means of every method on one tier (rows of result/seeds/seed_summary.csv for one tier and decoding):
    one row per method, ordered by the mean over the runs with the largest at the top. A learned method shows
    the range of its runs (thin segment), every run (dot) and the mean over the runs (tick); a rule has no
    training run and shows one hollow marker. The reference method takes the blue of the other figures and the
    remaining methods neutral tones, because the row labels identify the methods."""
    labels = labels or {}
    runs = _run_columns(summary)
    data = summary.sort_values("mean", ascending=True).reset_index(drop=True)
    use_scifig(width_mm, height_mm if height_mm is not None else 14 + 4.6 * len(data))
    fig, ax = plt.subplots()
    for position, row in data.iterrows():
        method = str(row["method"])
        if str(row.get("kind", "learned")) == "rule":
            ax.scatter([row["mean"]], [position], s=16, facecolors="none", edgecolors=MUTED, linewidths=0.9, zorder=3)
            continue
        colour = OI["blue"] if method == reference else CONTEXT
        values = [float(row[c]) for c in runs if pd.notna(row.get(c))]
        if len(values) > 1:
            ax.hlines(position, min(values), max(values), color=colour, lw=1.0, zorder=2)
        ax.scatter(values, [position] * len(values), s=15, color=colour, edgecolors="white", linewidths=0.5, zorder=3)
        ax.vlines(row["mean"], position - 0.3, position + 0.3, color=colour, lw=1.3, zorder=4)
    ax.set_yticks(range(len(data)), [labels.get(m, m) for m in data["method"]])
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=CONTEXT, marker="o", ls="", markersize=3.6, markeredgecolor="white",
                      markeredgewidth=0.5, label="Training run (seed)"),
               Line2D([], [], color=CONTEXT, marker="|", ls="", markersize=7, markeredgewidth=1.3,
                      label="Mean of the runs")]
    if (data.get("kind", pd.Series(dtype=str)) == "rule").any():
        handles.append(Line2D([], [], color=MUTED, marker="o", ls="", markersize=4, markerfacecolor="none",
                              markeredgewidth=0.9, label="Dispatching rule"))
    ax.legend(handles=handles, loc="lower right")
    if out_stem:
        save(fig, out_stem)
    return fig


def _block_series(blocks: pd.DataFrame, method: str) -> pd.DataFrame:
    part = blocks[blocks["method"] == method].sort_values("block_start")
    return part.assign(x=(part["block_start"] + part["block_end"]) / 2.0)


def _mark_window(axis, window, text: str | None = "window of the readout") -> None:
    """Light band over the iterations of the training-pool readout, with its name at the top of the band."""
    if not window:
        return
    axis.axvspan(window[0], window[1], color="black", alpha=0.05, lw=0, zorder=0)
    if text:
        axis.text((window[0] + window[1]) / 2.0, 0.985, text, transform=axis.get_xaxis_transform(), ha="center",
                  va="top", fontsize=7)


def plot_seed_curves(blocks: pd.DataFrame, methods: Sequence[str], out_stem=None, labels: dict | None = None,
                     window=None, width_mm: float = 120, height_mm: float = 72,
                     ylabel: str = "Greedy fulfillment rate on the pool instance"):
    """Training-pool curves of a few methods on one axis (rows of result/seeds/seed_training_curve.csv): per
    method the mean over the runs of the block means (line, in the style of the method) and the range of the runs
    (band). ``window`` shades the iterations of the readout. The legend sits below the axes, so it covers no
    curve. Meant for up to four methods, the 2 x 2 design of the fluid guidance; for more methods use
    ``plot_seed_curve_panels``."""
    labels = labels or {}
    use_scifig(width_mm, height_mm)
    fig, ax = plt.subplots()
    for index, method in enumerate(methods):
        part = _block_series(blocks, method)
        if part.empty:
            continue
        colour, linestyle, _ = style_of(method, index)
        if part["n_runs"].max() > 1:
            ax.fill_between(part["x"], part["min"], part["max"], color=colour, alpha=0.15, lw=0)
        ax.plot(part["x"], part["mean"], color=colour, ls=linestyle, lw=1.2, label=labels.get(method, method))
    _mark_window(ax, window)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_xlim(float(blocks["block_start"].min()), float(blocks["block_end"].max()))
    ax.margins(y=0.12)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.6, handletextpad=0.5)
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
    if out_stem:
        save(fig, out_stem)
    return fig


def plot_seed_curve_panels(blocks: pd.DataFrame, reference: str, comparators: Sequence[str], out_stem=None,
                           labels: dict | None = None, window=None, ncols: int = 2, width_mm: float = 181,
                           panel_height_mm: float = 44, ylabel: str = "Greedy fulfillment rate"):
    """One small panel per compared method: the training-pool curve of the reference method (blue, solid) against
    that of the method named in the panel title (neutral, dashed), each as the mean over the runs with the range
    of the runs as a band. The panels share both axes, so their heights compare directly."""
    labels = labels or {}
    comparators = [m for m in comparators if (blocks["method"] == m).any()]
    if not comparators:
        return None
    ncols = max(1, min(ncols, len(comparators)))
    nrows = math.ceil(len(comparators) / ncols)
    use_scifig(width_mm, 12 + panel_height_mm * nrows)
    fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    ref = _block_series(blocks, reference)
    flat = list(axes.ravel())
    for letter, axis, comparator in zip("abcdefghijkl", flat, comparators):
        part = _block_series(blocks, comparator)
        for frame, colour, linestyle in ((part, CONTEXT, "--"), (ref, OI["blue"], "-")):
            if frame.empty:
                continue
            if frame["n_runs"].max() > 1:
                axis.fill_between(frame["x"], frame["min"], frame["max"], color=colour, alpha=0.15, lw=0)
            axis.plot(frame["x"], frame["mean"], color=colour, ls=linestyle, lw=1.1)
        _mark_window(axis, window, text=None)
        axis.set_title(f"({letter}) {labels.get(comparator, comparator)}", loc="left", fontsize=8)
        axis.set_xlim(float(blocks["block_start"].min()), float(blocks["block_end"].max()))
    for axis in flat[len(comparators):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Iteration")
    for row in axes:
        row[0].set_ylabel(ylabel)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=OI["blue"], ls="-", lw=1.1, label=labels.get(reference, reference)),
               Line2D([], [], color=CONTEXT, ls="--", lw=1.1, label="Method named in the panel title")]
    if window:
        handles.append(Patch(facecolor="black", alpha=0.05, edgecolor="none", label="Window of the readout"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handletextpad=0.5)
    fig.tight_layout(rect=(0.0, 0.045 if nrows > 1 else 0.1, 1.0, 1.0))
    if out_stem:
        save(fig, out_stem)
    return fig

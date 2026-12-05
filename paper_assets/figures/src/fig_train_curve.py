"""Fig. 7 of the manuscript (``train_curve``): one panel per validation instance with the validation
fulfilment of the FSHGRL policy (result/ours/run1/val_curve.csv: one greedy episode per validation instance every
val_every iterations; raw trace, centred moving average and the validation-selected checkpoint of train_meta.yaml),
each panel scaled to the range of its own curve. COMPARATORS adds a last panel with the smoothed validation
fulfilment of the listed learned methods (conv_<method>.csv written by result/aggregate.py); the manuscript
compares the learned methods on the test configurations instead, so it is empty. With several training runs
(FSHGRL_RUNS, see _common.py) the runs are overlaid in the panel of each validation instance: one colour, line
style and marker per run, the moving average as the line of the run, the single validations as a thin light
trace and the checkpoint selected in that run as a marker. Zero-argument: edit INSTANCES / COMPARATORS.
"""
import re

import pandas as pd
import yaml
from _common import AGG_DIR, OUT_DIR, RESULT, RUNS, require

from result.plot import plot_validation_panels, plot_validation_runs
from result.stats import METHOD_LABELS

INSTANCES = ["DDT500_num50", "DDT1200_num100"]
COMPARATORS: list[str] = []                       # e.g. ["ours", "hsddqn", "hgnn_ppo"] for a third panel


def _instance_label(instance_id: str) -> str:
    match = re.search(r"DDT(\d+)_num(\d+)", instance_id)
    return f"(DDT, S) = ({match.group(1)}, {match.group(2)})" if match else instance_id


def _checkpoint(run: str, val_curve: pd.DataFrame) -> int | None:
    meta = RESULT / "ours" / run / "train_meta.yaml"
    if meta.exists():
        value = (yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("best_val_iteration")
        if value is not None:
            return int(value)
    means = val_curve.groupby("epoch")["fulfillment_rate"].mean()
    return int(means.idxmax()) if not means.empty else None


def main() -> None:
    curves = [RESULT / "ours" / run / "val_curve.csv" for run in RUNS]
    if not require(*curves):
        return
    frames = [pd.read_csv(path) for path in curves]
    labels = {i: _instance_label(i) for i in INSTANCES}
    if len(RUNS) > 1:
        fig = plot_validation_runs(frames, OUT_DIR / "train_curve", instances=INSTANCES,
                                   checkpoints=[_checkpoint(run, frame) for run, frame in zip(RUNS, frames)],
                                   run_labels=[f"Seed {run[3:]}" for run in RUNS], smooth_window=9,
                                   instance_labels=labels)
    else:
        series = [(pd.read_csv(AGG_DIR / f"conv_{m}.csv"), m) for m in COMPARATORS if (AGG_DIR / f"conv_{m}.csv").exists()]
        fig = plot_validation_panels(curves[0], series, OUT_DIR / "train_curve", instances=INSTANCES,
                                     checkpoint=_checkpoint(RUNS[0], frames[0]), smooth_window=9, labels=METHOD_LABELS,
                                     instance_labels=labels, width_mm=181, height_mm=58)
    print(f"[FIG] {fig}")


if __name__ == "__main__":
    main()

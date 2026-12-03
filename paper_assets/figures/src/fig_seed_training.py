"""Seed replication, the training-pool curves (result/seeds/seed_training_curve.csv written by result/seeds.py):
after every update the current policy runs one greedy episode on the pool instance of that iteration, and the
curves show block means of that fulfilment, as the mean over the training runs (line) and their range (band).

- ``seed_training_fluid``: the 2 x 2 design of the fluid guidance on one axis (FSHGRL, FSHGRL-NFe, FSHGRL-NM,
  FSHGRL-NF);
- ``seed_training_methods``: one small panel per remaining learned method against FSHGRL.

The shaded iterations are the window of the readout (configs/runs.yaml replication.curve_window, read from
result/seeds/seed_training_window.csv). Zero-argument: edit FLUID / OTHERS."""
import pandas as pd
from _common import OUT_DIR, RESULT, require

from result.plot import plot_seed_curve_panels, plot_seed_curves
from result.stats import METHOD_LABELS

REFERENCE = "ours"
FLUID = ["ours", "nfe", "nm", "nf"]
OTHERS = ["ng", "na", "hgnn_ppo", "hsddqn"]


def _window() -> tuple | None:
    path = RESULT / "seeds" / "seed_training_window.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    return (int(table["window_first"].iloc[0]), int(table["window_last"].iloc[0])) if not table.empty else None


def main() -> None:
    path = RESULT / "seeds" / "seed_training_curve.csv"
    if not require(path):
        return
    blocks = pd.read_csv(path)
    window = _window()
    fluid = [m for m in FLUID if (blocks["method"] == m).any()]
    if fluid:
        print("[FIG]", plot_seed_curves(blocks, fluid, OUT_DIR / "seed_training_fluid", METHOD_LABELS, window=window))
    others = [m for m in OTHERS if (blocks["method"] == m).any()]
    if others and (blocks["method"] == REFERENCE).any():
        print("[FIG]", plot_seed_curve_panels(blocks, REFERENCE, others, OUT_DIR / "seed_training_methods",
                                              METHOD_LABELS, window=window))


if __name__ == "__main__":
    main()

"""Seed replication, figure ``seed_replication``: the mean fulfilment of every method on the fifteen benchmark
configurations for each training run (seed), with the range of the runs and their mean, and the dispatching
rules as single values (result/seeds/seed_summary.csv written by result/seeds.py; greedy decoding). The methods
are ordered by their mean over the runs. Zero-argument: edit TIER / DECODE."""
import pandas as pd
from _common import OUT_DIR, RESULT, require

from result.plot import plot_seed_dots
from result.stats import METHOD_LABELS

TIER, DECODE = "benchmark", "greedy"


def main() -> None:
    path = RESULT / "seeds" / "seed_summary.csv"
    if not require(path):
        return
    summary = pd.read_csv(path)
    tier = TIER if (summary["tier"] == TIER).any() else summary["tier"].iloc[0]
    part = summary[(summary["tier"] == tier) & (summary["decode"] == DECODE)]
    if part.empty:
        print(f"[SKIP] no {DECODE} rows of tier {tier} in {path}")
        return
    print("[FIG]", plot_seed_dots(part, OUT_DIR / "seed_replication", labels=METHOD_LABELS,
                                  xlabel="Mean fulfillment rate over the test configurations"))


if __name__ == "__main__":
    main()

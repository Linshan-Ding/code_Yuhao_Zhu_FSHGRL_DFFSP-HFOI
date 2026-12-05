"""Shared constants of the figure scripts: paths, method labels, skip helper."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# FSHGRL_RESULT_DIR / FSHGRL_FIG_DIR redirect the inputs and outputs (used by scripts/run_00_smoke.py)
RESULT = Path(os.environ.get("FSHGRL_RESULT_DIR", ROOT / "result"))
OUT_DIR = Path(os.environ.get("FSHGRL_FIG_DIR", ROOT / "paper_assets" / "figures" / "generated"))


def _override(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    return Path(value) if Path(value).is_absolute() else ROOT / value


# The figures of several training runs (scripts/run_15_paper_seeds.py): FSHGRL_EVAL_FILE names the evaluation
# records, FSHGRL_AGG_DIR the folder of the aggregates of result/aggregate.py and FSHGRL_RUNS the run folders
# (comma-separated, ``1,2,3``); the defaults are the base experiment with its single run.
EVAL_FILE = _override("FSHGRL_EVAL_FILE", RESULT / "eval_results.csv")
AGG_DIR = _override("FSHGRL_AGG_DIR", RESULT)
RUNS = [n if n.startswith("run") else f"run{n}"
        for n in re.split(r"[,\s]+", os.environ.get("FSHGRL_RUNS", "")) if n] or ["run1"]


def require(*paths: Path) -> bool:
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print("[SKIP] missing input(s): " + ", ".join(str(p) for p in missing))
        return False
    return True

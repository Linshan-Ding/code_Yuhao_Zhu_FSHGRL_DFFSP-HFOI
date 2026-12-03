"""Print the code fingerprint of this checkout: the SHA-256 that every training run records as
``code_fingerprint`` in its config_snapshot.yaml (result/logger.py ``code_fingerprint``), followed by the files
that enter it. Two runs with the same fingerprint were trained by the same code.

    python tools/code_fingerprint.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from result.logger import code_fingerprint, fingerprint_files  # noqa: E402

if __name__ == "__main__":
    print(code_fingerprint(ROOT))
    for name in fingerprint_files(ROOT):
        print("  " + name)

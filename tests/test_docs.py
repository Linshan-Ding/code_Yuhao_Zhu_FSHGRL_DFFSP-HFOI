"""docs/paper-code-map.md stays in step with the code: every reference of the form ``file::name`` names an existing
file and, in it, an existing function, class, ``Class.method``, YAML key path or test function; every plain file
reference in back-ticks exists as well."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "paper-code-map.md"


def _python_names(path: Path) -> set:
    """Functions, classes and ``Class.method`` names (methods and properties) defined in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            names |= {f"{node.name}.{item.name}" for item in node.body
                      if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return names


def _has_key_path(path: Path, dotted: str) -> bool:
    node = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def test_every_reference_of_the_paper_code_map_exists():
    text = MAP.read_text(encoding="utf-8")
    spans = re.findall(r"`([^`]+)`", text)
    references = [s for s in spans if "::" in s]
    assert len(references) >= 100, len(references)             # the table is not empty and the pattern still matches
    missing = []
    for reference in references:
        name, symbol = reference.split("::", 1)
        path = ROOT / name
        if not path.exists():
            missing.append(f"{reference}: no file {name}")
        elif path.suffix == ".py":
            if symbol not in _python_names(path):
                missing.append(f"{reference}: {symbol} is not defined in {name}")
        elif path.suffix in (".yaml", ".yml"):
            if not _has_key_path(path, symbol):
                missing.append(f"{reference}: no key {symbol} in {name}")
        else:
            missing.append(f"{reference}: unsupported file type")
    files = [s for s in spans if "::" not in s and re.fullmatch(r"[\w./-]+\.(py|csv|yaml|md)", s)]
    for name in files:
        if not (ROOT / name).exists():
            missing.append(f"{name}: no such file")
    folders = [s for s in spans if re.fullmatch(r"[\w./-]+/", s)]
    for name in folders:
        if not (ROOT / name).is_dir():
            missing.append(f"{name}: no such folder")
    assert not missing, "\n".join(missing)


def test_the_map_names_the_settings_the_manuscript_states():
    """The reward and the mask settings named in the map hold the values the manuscript states."""
    env = (yaml.safe_load((ROOT / "configs" / "env.yaml").read_text(encoding="utf-8")) or {})["env"]
    assert env["discard_penalty"] == 1.0 and env["progress_reward_coeff"] == 0.0       # Eq. (30): no further term
    assert env["fluid_mask"] is True and float(env["fluid_mask_threshold"]) == 1e-5 and env["order_top_k"] == 5
    assert str(env["fluid_features"]) == "on" and env["fluid_backend"] == "scipy"

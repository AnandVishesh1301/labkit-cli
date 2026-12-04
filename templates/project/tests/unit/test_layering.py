"""Domain modules stay pure: no torch/transformers/IO-layer imports."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "{{package}}"
DOMAIN = ["textstats.py"]  # add pure modules here as the project grows
BANNED = {"torch", "transformers", "datasets", "peft", "trl", "vllm", "wandb"}


def test_domain_modules_do_not_import_heavy_or_io() -> None:
    bad = []
    for name in DOMAIN:
        for node in ast.walk(ast.parse((SRC / name).read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if m.split(".")[0] in BANNED or m.endswith("_io"):
                    bad.append(f"{name}: {m}")
    assert not bad, bad

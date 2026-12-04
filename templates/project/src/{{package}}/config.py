"""The only YAML reader: cell/base config -> frozen dataclasses."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for an invalid or inconsistent config."""


@dataclass(frozen=True)
class Paths:
    """Where a cell writes (from the labkit runner env, or local defaults).

    Attributes:
        cell_nfs: Light outputs (manifest, metrics, small results).
        cell_local: Heavy outputs; None when the node has no local disk.
    """

    cell_nfs: Path
    cell_local: Path | None


@dataclass(frozen=True)
class CellConfig:
    """One cell of a run-set."""

    run_set_id: str
    project: str
    stage: str
    cell_id: str
    code_sha: str
    params: dict[str, Any] = field(default_factory=dict)
    paths: Paths | None = None


def load_config(cell_yaml: Path) -> CellConfig:
    """Load a labkit cell.yaml merged over configs/base.yaml.

    Raises:
        ConfigError: On missing keys or an unpinned model revision.
    """
    raw = yaml.safe_load(cell_yaml.read_text())
    base_path = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
    base = yaml.safe_load(base_path.read_text()) if base_path.exists() else {}
    params = {**(base.get("params") or {}), **(raw.get("params") or {})}
    if "model" in params and not params.get("revision"):
        raise ConfigError("model given without a pinned `revision` commit")
    nfs = os.environ.get("LAB_CELL_DIR_NFS") or str(cell_yaml.parent)
    local = os.environ.get("LAB_CELL_DIR_LOCAL") or ""
    try:
        return CellConfig(
            run_set_id=raw["run_set_id"],
            project=raw["project"],
            stage=raw["stage"],
            cell_id=raw["cell_id"],
            code_sha=os.environ.get("LAB_CODE_PIN_SHA")
            or raw.get("code_sha", ""),
            params=params,
            paths=Paths(Path(nfs), Path(local) if local else None),
        )
    except KeyError as err:
        raise ConfigError(f"cell.yaml missing {err}") from err

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from {{package}}.config import ConfigError, load_config


def _cell(tmp: Path, params: dict) -> Path:
    p = tmp / "cell.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "run_set_id": "20261004_x",
                "project": "p",
                "stage": "gen",
                "cell_id": "seed-0",
                "params": params,
            }
        )
    )
    return p


def test_cell_params_override_base_and_paths_default(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("LAB_CELL_DIR_NFS", raising=False)
    monkeypatch.delenv("LAB_CELL_DIR_LOCAL", raising=False)
    cfg = load_config(_cell(tmp_path, {"seed": 3}))
    assert cfg.params["seed"] == 3 and cfg.params["revision"]
    assert cfg.paths.cell_nfs == tmp_path and cfg.paths.cell_local is None


def test_unpinned_model_revision_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_cell(tmp_path, {"model": "x/y", "revision": ""}))

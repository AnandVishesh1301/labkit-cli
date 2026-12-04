from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from {{package}}.utils.run_io import (
    IdentityDriftError,
    cell_is_done,
    check_identity,
    write_manifest,
)

CFG = SimpleNamespace(
    project="p", run_set_id="20261004_x", stage="s", cell_id="c", code_sha="abc"
)


def test_manifest_roundtrip_and_identity_gate(tmp_path: Path) -> None:
    out = tmp_path / "metrics.json"
    out.write_text("{}")
    assert not cell_is_done(tmp_path)
    write_manifest(tmp_path, CFG, {"seed": 0}, [out])
    assert cell_is_done(tmp_path)
    assert check_identity(tmp_path, {"seed": 0}) is True
    with pytest.raises(IdentityDriftError):
        check_identity(tmp_path, {"seed": 1})


def test_changed_output_means_not_done(tmp_path: Path) -> None:
    out = tmp_path / "a.txt"
    out.write_text("x")
    write_manifest(tmp_path, CFG, {}, [out])
    out.write_text("y")
    assert not cell_is_done(tmp_path)


def test_other_nodes_local_outputs_are_trusted(
    tmp_path: Path, monkeypatch
) -> None:
    out = tmp_path / "ids.json"
    out.write_text("[]")
    monkeypatch.setenv("LAB_NODE", "node-a")
    monkeypatch.setattr(Path, "home", lambda: Path("/nonexistent-home"))
    write_manifest(tmp_path, CFG, {}, [out])
    out.unlink()
    assert not cell_is_done(tmp_path)  # this node's own output is gone
    monkeypatch.setenv("LAB_NODE", "node-b")
    assert cell_is_done(tmp_path)  # node-a's local output: trusted on node-b

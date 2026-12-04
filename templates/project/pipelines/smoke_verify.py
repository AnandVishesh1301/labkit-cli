"""CPU stage: aggregate every generate cell of the run-set (barrier)."""

from __future__ import annotations

import json

from loguru import logger

from {{package}}.config import CellConfig
from {{package}}.textstats import mean
from {{package}}.utils.run_io import cell_is_done, write_manifest


class GateError(RuntimeError):
    """A required upstream cell is missing or incomplete (exit code 2)."""


def run(cfg: CellConfig) -> None:
    """Check all upstream cells are done and write an aggregate summary."""
    assert cfg.paths is not None
    gen_root = cfg.paths.cell_nfs.parent.parent / cfg.params["upstream_stage"]
    cells = sorted(p for p in gen_root.iterdir() if p.is_dir())
    missing = [c.name for c in cells if not cell_is_done(c)]
    if not cells or missing:
        raise GateError(f"upstream cells not done: {missing or 'none found'}")
    rows = [json.loads((c / "metrics.json").read_text()) for c in cells]
    summary = {
        "cells": len(rows),
        "distinct_1_mean": mean([r["distinct_1"] for r in rows]),
        "devices": sorted({r["device"] for r in rows}),
    }
    out = cfg.paths.cell_nfs / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    write_manifest(
        cfg.paths.cell_nfs, cfg, {"upstream": [c.name for c in cells]}, [out]
    )
    logger.info("summary {}", summary)

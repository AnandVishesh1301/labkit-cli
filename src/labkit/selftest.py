"""Fleet self-test job: `python -m labkit.selftest --cell <cell.yaml>`.

Stage `gpu`: matmul for `seconds` on the assigned device (CPU if none),
write `metrics.json` (NFS cell dir) and a small heavy file (local cell dir).
`alloc_gib: G` keeps G GiB allocated on the device meanwhile (packing checks).
Stage `verify`: read every `gpu` cell's metrics of the run-set and check
them. `fail_on_attempt: N` makes attempt N exit 1 (exercises retries).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from labkit.domain.jobs import EXIT_GATE


def run_gpu(params: Mapping[str, Any], local: str) -> dict[str, Any]:
    """Matmul for params['seconds']; return metrics."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n = int(params.get("size", 1024))
    pad = torch.empty(
        int(float(params.get("alloc_gib", 0)) * 1024**3),
        dtype=torch.uint8,
        device=dev,
    )
    x = torch.randn(n, n, device=dev)
    t0, iters = time.monotonic(), 0
    while time.monotonic() - t0 < float(params.get("seconds", 5)):
        x = (x @ x).clamp_(-1, 1)
        iters += 1
    if dev == "cuda":
        torch.cuda.synchronize()
    del pad
    metrics = {
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "iters": iters,
        "node": os.environ.get("LAB_NODE", ""),
        "attempt": os.environ.get("LAB_ATTEMPT", ""),
        "code_sha": os.environ.get("LAB_CODE_PIN_SHA", ""),
        "smoke": os.environ.get("LAB_SMOKE") == "1",
        "peak_mem_reserved_gib": (
            torch.cuda.max_memory_reserved() / 1024**3 if dev == "cuda" else 0.0
        ),
    }
    if local:
        Path(local, "heavy.bin").write_bytes(os.urandom(1024))
    return metrics


def run_verify(nfs: Path) -> dict[str, Any]:
    """Check all sibling `gpu` cells wrote sane metrics."""
    gpu_dir = nfs.parent.parent / "gpu"
    cells = sorted(gpu_dir.glob("*/metrics.json"))
    if not cells:
        print(f"no gpu cell metrics under {gpu_dir}", file=sys.stderr)
        raise SystemExit(EXIT_GATE)
    rows = [json.loads(p.read_text()) for p in cells]
    if not all(r["iters"] > 0 for r in rows):
        raise SystemExit(f"gpu cell without iterations: {rows}")
    return {"cells": len(rows), "nodes": sorted({r["node"] for r in rows})}


def main() -> int:
    """Run one self-test cell."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=Path, required=True)
    cell = yaml.safe_load(ap.parse_args().cell.read_text())
    params = cell["params"]
    attempt = int(os.environ.get("LAB_ATTEMPT", "1"))
    if params.get("fail_on_attempt") == attempt:
        print(f"failing on purpose at attempt {attempt}", flush=True)
        return 1
    nfs = Path(os.environ["LAB_CELL_DIR_NFS"])
    local = os.environ.get("LAB_CELL_DIR_LOCAL", "")
    if cell["stage"] == "verify":
        out = run_verify(nfs)
    else:
        out = run_gpu(params, local)
    (nfs / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

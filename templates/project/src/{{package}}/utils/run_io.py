"""Cell manifest, done-check and run_identity gate (project-owned).

Seeded from labkit (templates/project); contract in labkit's
docs/RESEARCH_DESIGN_CONTRACTS.md §3-4. The manifest is
written atomically and last; a done cell is reused only if its identity
matches, otherwise this raises instead of silently reusing or overwriting.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MANIFEST = "manifest.json"


class IdentityDriftError(RuntimeError):
    """A done cell was produced from different inputs than the current ones."""


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _node() -> str:
    return os.environ.get("LAB_NODE") or socket.gethostname().split(".")[0]


def _location(path: Path) -> str:
    """'nfs' for paths under HOME (shared), else 'local:<node>'."""
    home = Path.home().resolve()
    p = path.resolve()
    return "nfs" if p == home or home in p.parents else f"local:{_node()}"


def cell_is_done(cell_dir: Path) -> bool:
    """Manifest present and every output visible from here has its hash.

    Outputs on another node's local disk cannot be checked from this node;
    their recorded hash is trusted.
    """
    try:
        man = json.loads((cell_dir / MANIFEST).read_text())
    except FileNotFoundError:
        return False
    here = {"nfs", f"local:{_node()}"}
    for out in man.get("outputs", []):
        if out.get("location", "nfs") not in here:
            continue
        p = Path(out["path"])
        if not p.exists() or sha256_file(p) != out["sha256"]:
            return False
    return True


def check_identity(cell_dir: Path, current: Mapping[str, Any]) -> bool:
    """True if the cell is done with identical identity; raise on drift."""
    if not cell_is_done(cell_dir):
        return False
    recorded = json.loads((cell_dir / MANIFEST).read_text())["run_identity"]
    if recorded != json.loads(json.dumps(current)):
        drift = sorted(
            k
            for k in set(recorded) | set(current)
            if recorded.get(k) != current.get(k)
        )
        raise IdentityDriftError(f"{cell_dir}: run_identity drift in {drift}")
    return True


def write_manifest(
    cell_dir: Path,
    cfg: Any,
    run_identity: Mapping[str, Any],
    outputs: list[Path],
    inputs: Mapping[str, Any] | None = None,
) -> Path:
    """Write the provenance manifest (call last, after all outputs)."""
    man = {
        "schema_version": SCHEMA_VERSION,
        "project": cfg.project,
        "run_set_id": cfg.run_set_id,
        "stage": cfg.stage,
        "cell_id": cfg.cell_id,
        "code_sha": cfg.code_sha,
        "uv_lock_sha256": os.environ.get("LAB_UV_LOCK_SHA256", ""),
        "node": os.environ.get("LAB_NODE", socket.gethostname()),
        "created_at": time.time(),
        "inputs": dict(inputs or {}),
        "run_identity": dict(run_identity),
        "outputs": [
            {
                "path": str(p),
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
                "location": _location(p),
            }
            for p in outputs
        ],
    }
    path = cell_dir / MANIFEST
    atomic_write_json(path, man)
    return path

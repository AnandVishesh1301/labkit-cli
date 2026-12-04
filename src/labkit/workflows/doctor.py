"""`lab doctor`: check this node's environment, labd and cron entry."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from labkit.io.atomic_io import read_json_or_none
from labkit.io.bus_io import Bus
from labkit.io.env_io import (
    LabPaths,
    hostname,
    labkit_root,
    load_fleet,
    pathns,
)
from labkit.io.proc_io import is_alive, other_pids_running
from labkit.workflows.bootstrap import CRON_TAG, LABD_MODULE


def node_checks() -> list[tuple[str, bool, str]]:
    """Check this node; one `(name, passed, detail)` per check."""
    host, ns = hostname(), pathns()
    fleet = load_fleet()
    checks: list[tuple[str, bool, str]] = []
    pol = fleet.nodes.get(host)
    checks.append(("node in fleet", pol is not None, host))
    checks.append(("pathns", pol is None or pol.pathns == ns, ns))
    for var in ("LAB_ROOT", "HF_HOME", "UV_CACHE_DIR", "TMPDIR"):
        checks.append(
            (f"env {var}", bool(os.environ.get(var)), os.environ.get(var, ""))
        )
    checks.append(
        (
            "CUDA_DEVICE_ORDER",
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
            os.environ.get("CUDA_DEVICE_ORDER", ""),
        )
    )
    checks.append(
        (
            "UV_PYTHON_PREFERENCE",
            os.environ.get("UV_PYTHON_PREFERENCE") == "only-managed",
            os.environ.get("UV_PYTHON_PREFERENCE", ""),
        )
    )
    hf = Path(os.environ.get("HF_HOME", "/nonexistent"))
    checks.append(("HF_HOME exists", hf.is_dir(), str(hf)))
    if pol and pol.local:
        exists = Path(pol.local).is_dir()
        checks.append(("local dir", exists, pol.local))
        if exists:
            free = shutil.disk_usage(pol.local).free / 1024**3
            enough = free > pol.min_free_disk_gb
            checks.append(("local free disk", enough, f"{free:.0f} GiB"))
    bus = Bus(LabPaths.current().bus)
    hb = read_json_or_none(bus.node_dir(host) / "heartbeat.json") or {}
    skew = time.time() - bus.server_now()
    checks.append(
        ("clock skew vs NFS server < 5s", abs(skew) < 5, f"{skew:+.2f}s")
    )
    alive = bool(hb) and is_alive(hb.get("pid"), None, hb.get("boot_id"))
    checks.append(("labd running", alive, f"pid {hb.get('pid')}"))
    n = len(other_pids_running(LABD_MODULE))
    checks.append(("exactly one labd", n == 1, f"{n} running"))
    cron = subprocess.run(
        ["crontab", "-l"], capture_output=True, text=True, check=False
    ).stdout
    checks.append(("crontab entry", CRON_TAG in cron, ""))
    smi = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
    )
    checks.append(
        (
            "nvidia-smi",
            smi.returncode == 0,
            f"{len(smi.stdout.splitlines())} GPUs",
        )
    )
    checks.append(("labkit root", labkit_root().is_dir(), str(labkit_root())))
    return checks

"""nvidia-smi queries -> GpuSample (read-only)."""

from __future__ import annotations

import pwd
import subprocess
from collections import defaultdict
from pathlib import Path

from labkit.domain.fleet import GpuSample


class SmiError(RuntimeError):
    """nvidia-smi failed or timed out: GPU state is unknown."""


def _smi(args: list[str], timeout_s: float = 20.0) -> list[list[str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as err:
        raise SmiError(f"nvidia-smi {args[0]} failed: {err}") from err
    return [
        [c.strip() for c in line.split(",")]
        for line in out.splitlines()
        if line
    ]


def _reading(s: str) -> int | None:
    try:
        return int(float(s))
    except ValueError:
        return None


def pid_owner(pid: int) -> str | None:
    """Username owning `pid`, or None if the PID is not visible here."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Uid:"):
                return pwd.getpwuid(int(line.split()[1])).pw_name
    except (FileNotFoundError, ProcessLookupError, PermissionError, KeyError):
        return None
    return None


def sample_gpus() -> list[GpuSample]:
    """One reading of every GPU with the owners of its compute processes."""
    gpus = _smi(
        [
            "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
        ]
    )
    apps = _smi(["--query-compute-apps=gpu_uuid,pid"])
    owners: dict[str, list[str | None]] = defaultdict(list)
    pids: dict[str, list[int]] = defaultdict(list)
    for uuid, pid in apps:
        owners[uuid].append(pid_owner(int(pid)))
        pids[uuid].append(int(pid))
    samples = []
    for i, u, *fields in gpus:
        readings = [_reading(f) for f in fields]
        mem_used, mem_total, util = (r or 0 for r in readings)
        samples.append(
            GpuSample(
                index=int(i),
                uuid=u,
                mem_used_mib=mem_used,
                mem_total_mib=mem_total,
                util_pct=util,
                owners=tuple(owners.get(u, ())),
                pids=tuple(pids.get(u, ())),
                readable=None not in readings,
            )
        )
    return samples

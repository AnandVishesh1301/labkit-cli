"""GPU hold worker: one process per GPU, spawned by labd.

Holds `--mem-gb` in 1 GiB chunks, capped so `--reserve-gb` stays unused, and
keeps that reserve for the GPU's other processes (other users on a shared
GPU): when their usage grows into it, the holder frees chunks instead of
letting them run out of memory. Exits cleanly on SIGTERM (handoff/release)
or when `--ttl-s` elapses. Holds the node-local GPU slot lock for its
lifetime so no other process of this user starts there. Every shrink is
recorded as a `hold_shrunk` event under the hold id in `LAB_HOLD_ID`.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import sys
import time
from pathlib import Path

import setproctitle
from loguru import logger

from labkit.domain.events import EventKind
from labkit.domain.leases import chunks_to_release, hold_proctitle
from labkit.io.bus_io import Bus
from labkit.io.env_io import LabPaths, current_user, hostname

CHECK_S = 1.0  # how often the reserve is checked
GIB = 1024**3


def _lock(shm: Path, gpu: int) -> int:
    fd = os.open(shm / f"gpu{gpu}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def main() -> int:
    """Hold one GPU until SIGTERM or TTL."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--mem-gb", type=float, required=True)
    ap.add_argument("--ttl-s", type=float, required=True)
    ap.add_argument("--reserve-gb", type=float, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--shm", type=Path, required=True)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.gpu):
        logger.error("CUDA_VISIBLE_DEVICES must equal --gpu")
        return 2
    title = hold_proctitle(current_user(), a.label)
    setproctitle.setproctitle(title)
    try:
        lock_fd = _lock(a.shm, a.gpu)
    except BlockingIOError:
        logger.error("gpu {} slot lock busy", a.gpu)
        return 75

    stop = False

    def _stop(_sig: int, _frm: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    import torch

    if not torch.cuda.is_available():
        logger.error("cuda unavailable")
        return 1
    reserve_b = int(a.reserve_gb * GIB)
    free_b, _total_b = torch.cuda.mem_get_info(0)
    want_b = min(int(a.mem_gb * GIB), free_b - reserve_b)
    if want_b <= 0:
        logger.error("not enough free memory on gpu {}", a.gpu)
        return 75
    chunks = []
    while want_b > 0:
        n = min(GIB, want_b)
        chunks.append(torch.zeros(n // 2, dtype=torch.bfloat16, device="cuda"))
        want_b -= n

    def held_gb() -> float:
        return sum(c.numel() * 2 for c in chunks) / GIB

    logger.info(
        "holding gpu {} as {!r} (pid {}): {:.1f} GiB, reserve {:.1f} GiB, "
        "ttl {:.0f}s",
        a.gpu,
        title,
        os.getpid(),
        held_gb(),
        a.reserve_gb,
        a.ttl_s,
    )
    deadline = time.monotonic() + a.ttl_s
    while not stop and time.monotonic() < deadline:
        free_b, _ = torch.cuda.mem_get_info(0)
        k = chunks_to_release(
            free_b, reserve_b, [c.numel() * 2 for c in chunks]
        )
        if k:
            before = held_gb()
            del chunks[-k:]
            torch.cuda.empty_cache()
            logger.warning(
                "gpu {}: other processes need memory; hold shrunk to "
                "{:.1f} GiB",
                a.gpu,
                held_gb(),
            )
            Bus(LabPaths.current().bus).append_event(
                hostname(),
                EventKind.HOLD_SHRUNK,
                "WARN",
                gpu=a.gpu,
                hold=os.environ.get("LAB_HOLD_ID", ""),
                from_gb=round(before, 1),
                to_gb=round(held_gb(), 1),
            )
        time.sleep(CHECK_S)
    chunks.clear()
    torch.cuda.empty_cache()
    os.close(lock_fd)
    logger.info("released gpu {}", a.gpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""GPU lease state machine: free -> held -> handoff -> job -> held|free."""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace


class LeaseError(ValueError):
    """Raised on an illegal lease transition."""


def hold_proctitle(user: str, label: str) -> str:
    """Honest process title for a holder: ``<user>/<label>``.

    The owner is always shown; the label is the hold's purpose and may
    differ per hold. An empty label gives ``<user>/hold``. The label is
    sanitized to stay parseable by `proc_io.starttime`, which splits
    ``/proc/<pid>/stat`` on ``)``.

    Args:
        user: Login name of the holder's owner.
        label: Hold label; non-``[A-Za-z0-9._-]`` runs collapse to ``-``.

    Returns:
        The process title.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")
    return f"{user}/{safe}" if safe else f"{user}/hold"


class LeaseState(enum.StrEnum):
    """Lifecycle of one of this user's GPU leases."""

    HELD = "held"
    HANDOFF = "handoff"
    JOB = "job"


@dataclass(frozen=True)
class Lease:
    """This user's claim on one GPU of one node.

    Attributes:
        hold_id: Hold that owns (or owned) the GPU; None for a plain job.
        run_set_id: Run-set of the job on the GPU ("" for a hold).
        expires_at: Hold expiry in NFS server time (epoch s); None for jobs.
        pid: Holder or job-runner PID on the node.
        start: Start time of `pid` (clock ticks since boot).
        boot_id: Kernel boot id when `pid` was recorded.
        rehold: Return the GPU to its hold when the job ends.
        reserve_gb: GPU memory the holder always leaves unused (it shrinks
            its hold when other processes need it).
        shared: Other users' processes were on the GPU when it was held.
        started_at: NFS server time a packed job started (None otherwise);
            its `mem_gb` counts as taken on the GPU while it loads.
        borrow: The job borrows the GPU and yields it to other users.
    """

    gpu: int
    state: LeaseState
    hold_id: str | None = None
    label: str = ""
    run_set_id: str = ""
    mem_gb: float = 0.0
    expires_at: float | None = None
    jobkey: str | None = None
    pid: int | None = None
    start: int | None = None
    boot_id: str | None = None
    rehold: bool = False
    reserve_gb: float = field(kw_only=True)
    shared: bool = False
    started_at: float | None = None
    borrow: bool = False


def new_hold(
    gpu: int,
    hold_id: str,
    label: str,
    mem_gb: float,
    expires_at: float,
    reserve_gb: float,
    shared: bool = False,
) -> Lease:
    """Return a fresh HELD lease."""
    if mem_gb <= 0:
        raise LeaseError(f"mem_gb must be > 0: {mem_gb}")
    if reserve_gb < 0:
        raise LeaseError(f"reserve_gb must be >= 0: {reserve_gb}")
    return Lease(
        gpu=gpu,
        state=LeaseState.HELD,
        hold_id=hold_id,
        label=label,
        mem_gb=mem_gb,
        expires_at=expires_at,
        reserve_gb=reserve_gb,
        shared=shared,
    )


def begin_handoff(lease: Lease, jobkey: str, rehold: bool) -> Lease:
    """HELD -> HANDOFF for `jobkey`."""
    if lease.state is not LeaseState.HELD:
        raise LeaseError(f"gpu {lease.gpu}: handoff from {lease.state}")
    return replace(
        lease,
        state=LeaseState.HANDOFF,
        jobkey=jobkey,
        pid=None,
        start=None,
        rehold=rehold,
    )


def start_job(
    lease: Lease | None,
    gpu: int,
    jobkey: str,
    pid: int,
    start: int | None,
    boot_id: str,
    run_set_id: str = "",
    borrow: bool = False,
) -> Lease:
    """HANDOFF -> JOB, or (no lease) -> JOB for a job on a free GPU.

    Only a job on a free GPU may `borrow` it.
    """
    if lease is None:
        return Lease(
            gpu=gpu,
            state=LeaseState.JOB,
            jobkey=jobkey,
            run_set_id=run_set_id,
            pid=pid,
            start=start,
            boot_id=boot_id,
            reserve_gb=0.0,
            borrow=borrow,
        )
    if lease.state is not LeaseState.HANDOFF or lease.jobkey != jobkey:
        raise LeaseError(f"gpu {gpu}: start_job from {lease.state}")
    return replace(
        lease,
        state=LeaseState.JOB,
        run_set_id=run_set_id,
        pid=pid,
        start=start,
        boot_id=boot_id,
    )


def start_packed_job(
    gpu: int,
    jobkey: str,
    pid: int,
    start: int | None,
    boot_id: str,
    run_set_id: str,
    mem_gb: float,
    now: float,
) -> Lease:
    """JOB lease of a packed job; other packed jobs may share its GPU.

    Args:
        gpu: The GPU.
        jobkey: The job.
        pid: Its runner's PID.
        start: Start time of `pid`.
        boot_id: Kernel boot id.
        run_set_id: Its run-set.
        mem_gb: Its `gpu_mem_gb`.
        now: NFS server time of the start.
    """
    if mem_gb <= 0:
        raise LeaseError(f"gpu {gpu}: packed job without gpu_mem_gb")
    return Lease(
        gpu=gpu,
        state=LeaseState.JOB,
        jobkey=jobkey,
        run_set_id=run_set_id,
        mem_gb=mem_gb,
        pid=pid,
        start=start,
        boot_id=boot_id,
        reserve_gb=0.0,
        started_at=now,
    )


def young_job_mib(
    packed: Mapping[int, Sequence[Lease]], now: float, warmup_s: float
) -> dict[int, int]:
    """Memory of packed jobs still loading, per GPU.

    A job counts with its full `mem_gb` until `warmup_s` after its start:
    nvidia-smi shows its memory only once it has allocated it.

    Args:
        packed: Packed JOB leases per GPU.
        now: NFS server time.
        warmup_s: Seconds after its start a job counts as loading.
    """
    out: dict[int, int] = {}
    for g, jobs in packed.items():
        mib = sum(
            int(lz.mem_gb * 1024)
            for lz in jobs
            if lz.started_at is not None and now - lz.started_at < warmup_s
        )
        if mib:
            out[g] = mib
    return out


def end_job(lease: Lease, now: float) -> Lease | None:
    """JOB -> HELD (rehold with TTL left) or released (None)."""
    if lease.state is not LeaseState.JOB:
        raise LeaseError(f"gpu {lease.gpu}: end_job from {lease.state}")
    if (
        lease.rehold
        and lease.hold_id is not None
        and lease.expires_at is not None
        and lease.expires_at > now
    ):
        return replace(
            lease,
            state=LeaseState.HELD,
            jobkey=None,
            run_set_id="",
            pid=None,
            start=None,
            rehold=False,
        )
    return None


def hold_expired(lease: Lease, now: float) -> bool:
    """True if a HELD lease is past its expiry."""
    return (
        lease.state is LeaseState.HELD
        and lease.expires_at is not None
        and lease.expires_at <= now
    )


def job_lease_pids(
    leases: Iterable[Lease], run_set_id: str, jobkey: str = ""
) -> list[tuple[int, str]]:
    """Runner PIDs of JOB leases that a cancel of `run_set_id` covers.

    A lease matches when its `run_set_id` equals the request's and, if a
    `jobkey` is given, its jobkey equals it.

    Returns:
        `(pid, jobkey)` per matching lease, one per runner PID.
    """
    out: dict[int, str] = {}
    for lz in leases:
        if lz.state is not LeaseState.JOB or not lz.pid or lz.jobkey is None:
            continue
        if lz.run_set_id != run_set_id:
            continue
        if jobkey and lz.jobkey != jobkey:
            continue
        out.setdefault(lz.pid, lz.jobkey)
    return sorted(out.items())


def chunks_to_release(free_b: int, reserve_b: int, chunks_b: list[int]) -> int:
    """How many trailing hold chunks to free so `reserve_b` stays unused.

    Args:
        free_b: Unused GPU memory now.
        reserve_b: Memory the holder must leave unused for other processes.
        chunks_b: Sizes of the chunks the holder holds, in allocation order.

    Returns:
        The number of chunks, taken from the end, whose release brings the
        unused memory back to at least `reserve_b` (all of them if it cannot).
    """
    k, free = 0, free_b
    while free < reserve_b and k < len(chunks_b):
        k += 1
        free += chunks_b[-k]
    return k

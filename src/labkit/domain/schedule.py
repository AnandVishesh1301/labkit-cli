"""Decisions labd takes in a pass, as functions of the state passed in."""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from labkit.domain.allocate import (
    NO_PACKING,
    Allocation,
    GpuRequest,
    Packing,
    allocate,
)
from labkit.domain.fleet import Defaults, GpuSample, GpuState, NodePolicy
from labkit.domain.jobs import (
    EXIT_CANCELLED,
    EXIT_OK,
    EXIT_YIELDED,
    Job,
    JobState,
    Requirements,
)
from labkit.domain.leases import (
    Lease,
    LeaseState,
    job_lease_pids,
    young_job_mib,
)

HEAVY_WAIT_S = 900.0
CIRCUIT_BREAKER = 5
NODE_SILENT_S = 600.0  # heartbeat age at which a node counts as silent
LEND_COOLDOWN_S = 600.0  # quiet time a lendable GPU needs before a borrow


def node_eligible(job: Job, policy: NodePolicy) -> bool:
    """Whether a job's static requirements allow this node."""
    r = job.requirements
    if r.nodes and policy.name not in r.nodes:
        return False
    if r.heavy and (not policy.heavy_outputs or policy.local is None):
        return False
    if r.gpus > 0:
        if r.gpu_models and policy.gpu_model not in r.gpu_models:
            return False
        if r.min_vram_gb > policy.vram_gb:
            return False
        if r.borrow:
            return r.gpus <= len(policy.lendable)
        if r.gpus > len(policy.gpus) and not r.allow_forbidden:
            return False
    return True


def packs(r: Requirements, policy: NodePolicy) -> bool:
    """Whether a job runs packed on this node (see `Requirements.packable`).

    A node with `max_jobs_per_gpu` 1 packs nothing: every job keeps its GPUs.
    """
    return r.packable and policy.max_jobs_per_gpu > 1


def packing_view(
    packed: Mapping[int, Sequence[Lease]], now: float, warmup_s: float
) -> Packing:
    """The allocator's view of this user's packed jobs on a node.

    Args:
        packed: Packed JOB leases per GPU.
        now: NFS server time.
        warmup_s: The fleet's `pack_warmup_s`.
    """
    return Packing(
        jobs={g: len(jobs) for g, jobs in packed.items() if jobs},
        loading_mib=young_job_mib(packed, now, warmup_s),
    )


def candidate_order(job: Job) -> tuple[int, str]:
    """Sort key of waiting jobs: more GPUs first, then jobkey."""
    return (-job.requirements.gpus, job.jobkey)


@dataclass(frozen=True)
class RunSetRank:
    """What ranks a run-set's waiting jobs against those of other run-sets.

    Attributes:
        priority: Higher runs first.
        gpus_in_use: GPUs of its running jobs, on all nodes.
        submitted_at: Time of its first submit.
    """

    priority: int = 0
    gpus_in_use: int = 0
    submitted_at: float = 0.0


def schedule_order(
    jobs: Iterable[Job], ranks: Mapping[str, RunSetRank]
) -> list[Job]:
    """Order waiting jobs of several run-sets, first to start first.

    Higher priority first; then the run-set with fewer GPUs in use, so
    run-sets of equal priority take turns as their jobs start; then the
    earlier submit; then `candidate_order`.

    Args:
        jobs: Waiting jobs.
        ranks: Rank of every run-set that has a job in `jobs`.
    """

    def key(job: Job) -> tuple[int, int, float, int, str]:
        rank = ranks[job.run_set_id]
        return (
            -rank.priority,
            rank.gpus_in_use,
            rank.submitted_at,
            *candidate_order(job),
        )

    return sorted(jobs, key=key)


def cpu_job_fits(cpus: int, cpu_used: int, policy: NodePolicy) -> bool:
    """Whether a CPU-only job fits the node's thread budget.

    Args:
        cpus: Threads the job needs.
        cpu_used: Threads of this user's jobs already running on the node.
        policy: The node's policy.
    """
    return cpu_used + cpus <= policy.max_cpu_threads


@dataclass(frozen=True)
class Reservation:
    """A GPU window kept for one multi-GPU job that has waited too long."""

    run_set_id: str
    jobkey: str
    gpus: tuple[int, ...]


def reserve_window(
    jobs: Iterable[Job],
    policy: NodePolicy,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    waiting_since: Mapping[tuple[str, str], float],
    now: float,
    packed: Collection[int] = (),
) -> tuple[Reservation | None, dict[tuple[str, str], float]]:
    """Reserve a window for the first multi-GPU job that waited too long.

    A job qualifies after HEAVY_WAIT_S if a window would fit it once this
    user's processes without a lease are gone; its holds count as usable
    when the job may take them. GPUs with packed jobs are not usable. A
    borrowing job never reserves: it waits for other users, not for jobs.

    Args:
        jobs: Waiting jobs in scheduling order.
        policy: The node's policy.
        states: Current classification per GPU index.
        leases: This user's leases on the node, by GPU index.
        waiting_since: When each multi-GPU job, as `(run_set_id, jobkey)`,
            was first seen waiting.
        now: Current time, on the clock of `waiting_since`.
        packed: GPUs that carry packed jobs of this user.

    Returns:
        The reservation, or None, and the first-seen time of every
        multi-GPU job reached that `waiting_since` does not have yet.
    """
    optimistic = {
        g: GpuState.FREE
        if s is GpuState.MINE and g not in leases and g not in packed
        else s
        for g, s in states.items()
    }
    held = {g: lz for g, lz in leases.items() if lz.state is LeaseState.HELD}
    first_seen: dict[tuple[str, str], float] = {}
    for job in jobs:
        r = job.requirements
        if r.gpus < 2 or r.borrow:
            continue
        ident = (job.run_set_id, job.jobkey)
        first = waiting_since.get(ident)
        if first is None:
            first = first_seen.setdefault(ident, now)
        if now - first < HEAVY_WAIT_S:
            continue
        alloc = allocate(
            policy,
            optimistic,
            held,
            GpuRequest(count=r.gpus, use_held=r.use_held),
        )
        if alloc.ok:
            return Reservation(*ident, alloc.gpus), first_seen
    return None, first_seen


def job_request(
    r: Requirements, share_reserve_gb: float, pack: bool = False
) -> GpuRequest:
    """What a GPU job asks the allocator for.

    Args:
        r: The job's requirements.
        share_reserve_gb: Memory a shared GPU must have unused on top of
            the job's `gpu_mem_gb`.
        pack: The job runs packed (`packs`).
    """
    return GpuRequest(
        count=r.gpus,
        explicit=r.explicit_gpus or None,
        use_held=r.use_held,
        hold_label=r.hold_label,
        allow_forbidden=r.allow_forbidden,
        share=r.share,
        need_mib=int((r.gpu_mem_gb + share_reserve_gb) * 1024),
        pack=pack,
        pack_mib=int(r.gpu_mem_gb * 1024) if pack else 0,
        borrow=r.borrow,
    )


def place_job(
    job: Job,
    policy: NodePolicy,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    samples: Mapping[int, GpuSample],
    reservation: Reservation | None,
    share_reserve_gb: float,
    packing: Packing = NO_PACKING,
    cooling: Collection[int] = (),
) -> Allocation:
    """Pick GPUs a waiting GPU job can start on now.

    GPUs reserved for another job count as busy, and so do the `cooling`
    GPUs for a job that borrows. A job that `packs` may join GPUs carrying
    only packed jobs of this user (`packing`).
    """
    view = dict(states)
    if reservation is not None and (job.run_set_id, job.jobkey) != (
        reservation.run_set_id,
        reservation.jobkey,
    ):
        for g in reservation.gpus:
            view[g] = GpuState.BUSY_UNKNOWN
    if job.requirements.borrow:
        for g in cooling:
            view[g] = GpuState.BUSY_UNKNOWN
    return allocate(
        policy,
        view,
        leases,
        job_request(
            job.requirements, share_reserve_gb, packs(job.requirements, policy)
        ),
        samples,
        packing,
    )


def mask_contended(
    states: Mapping[int, GpuState], contended: Collection[int]
) -> dict[int, GpuState]:
    """Report free GPUs that a job just found contended as busy."""
    return {
        g: GpuState.BUSY_UNKNOWN if s is GpuState.FREE and g in contended else s
        for g, s in states.items()
    }


@dataclass(frozen=True)
class YieldTarget:
    """A runner whose job is to give its GPUs back.

    Attributes:
        pid: The runner.
        gpus: The job's GPUs on this node.
        taken: Those of its GPUs that other users' processes are on.
        others: Other users' processes on `taken`.
    """

    pid: int
    run_set_id: str
    jobkey: str
    gpus: tuple[int, ...]
    taken: tuple[int, ...] = ()
    others: int = 0


def borrowers_to_yield(
    leases: Mapping[int, Lease], others: Mapping[int, int]
) -> list[YieldTarget]:
    """Borrowing jobs that another user's processes have joined.

    Args:
        leases: This user's leases on the node, by GPU index.
        others: Other users' processes per GPU that every sample of the
            pass showed (`others_present`).

    Returns:
        One target per runner, sorted by PID.
    """
    by_runner: dict[int, list[Lease]] = {}
    for lz in leases.values():
        if lz.state is LeaseState.JOB and lz.borrow and lz.pid:
            by_runner.setdefault(lz.pid, []).append(lz)
    targets = []
    for pid, lzs in sorted(by_runner.items()):
        gpus = tuple(sorted(lz.gpu for lz in lzs))
        taken = tuple(g for g in gpus if others.get(g, 0))
        if taken:
            targets.append(
                YieldTarget(
                    pid,
                    lzs[0].run_set_id,
                    lzs[0].jobkey or "",
                    gpus,
                    taken,
                    sum(others[g] for g in taken),
                )
            )
    return targets


def pause_targets(
    runners: Mapping[int, tuple[str, str, int]],
    leases: Mapping[int, Lease],
    run_set_id: str,
    packed: Mapping[int, Sequence[Lease]],
) -> list[YieldTarget]:
    """Runners of `run_set_id` that `lab pause --now` stops.

    Args:
        runners: `(run_set_id, jobkey, cpus)` per tracked runner PID.
        leases: This user's leases on the node, by GPU index.
        run_set_id: The paused run-set.
        packed: This user's packed JOB leases per GPU.

    Returns:
        One target per runner, sorted by PID.
    """
    gpus: dict[int, list[int]] = {}
    for lz in itertools.chain(leases.values(), *packed.values()):
        if lz.state is LeaseState.JOB and lz.pid:
            gpus.setdefault(lz.pid, []).append(lz.gpu)
    return [
        YieldTarget(pid, run_set_id, key, tuple(sorted(gpus.get(pid, ()))))
        for pid, key in cancel_targets(runners, leases, run_set_id, "", packed)
    ]


def cooling_gpus(others_seen: Mapping[int, float], now: float) -> set[int]:
    """Lendable GPUs another user was on less than LEND_COOLDOWN_S ago.

    Args:
        others_seen: Last NFS server time per lendable GPU at which it had
            another user's process.
        now: NFS server time.
    """
    return {g for g, t in others_seen.items() if now - t < LEND_COOLDOWN_S}


def next_fail_streak(streak: int, rc: int | None) -> int:
    """Consecutive failures of a run-set on this node after a runner ended.

    A cancelled or yielded attempt leaves the count as it is.

    Args:
        streak: The count before this runner.
        rc: Exit code of the runner's attempt; None when it left no
            record.
    """
    if rc in (EXIT_CANCELLED, EXIT_YIELDED):
        return streak
    return 0 if rc == EXIT_OK else streak + 1


def breaker_trips(streak: int) -> bool:
    """Whether a failure streak pauses the run-set."""
    return streak >= CIRCUIT_BREAKER


class HoldRequestError(ValueError):
    """Raised when a hold request asks for more than the fleet allows."""


@dataclass(frozen=True)
class HoldSpec:
    """A hold request with the fleet defaults applied.

    Attributes:
        request: What to allocate; `need_mib` is `mem_gb` plus the reserve.
        mem_gb: Memory each holder takes.
        reserve_gb: Memory each holder leaves unused.
    """

    request: GpuRequest
    mem_gb: float
    reserve_gb: float
    ttl_h: float


def hold_spec(body: Mapping[str, Any], defaults: Defaults) -> HoldSpec:
    """Translate the body of a hold request.

    Raises:
        HoldRequestError: `ttl_h` is above the fleet maximum.
    """
    ttl_h = float(body.get("ttl_h") or defaults.hold_ttl_default_h)
    if ttl_h > defaults.hold_ttl_max_h:
        raise HoldRequestError(f"ttl_h > max {defaults.hold_ttl_max_h}")
    explicit = tuple(body["gpus"]) if body.get("gpus") else None
    mem_gb = float(body["mem_gb"])
    reserve_gb = float(
        defaults.hold_share_reserve_gb
        if body.get("reserve_gb") is None
        else body["reserve_gb"]
    )
    request = GpuRequest(
        count=int(body.get("count") or 1),
        explicit=explicit,
        allow_forbidden=bool(body.get("allow_forbidden")),
        share=bool(body.get("share")),
        need_mib=int((mem_gb + reserve_gb) * 1024),
        max_util_pct=int(body.get("max_util", 100)),
    )
    return HoldSpec(request, mem_gb, reserve_gb, ttl_h)


def request_expired(body: Mapping[str, Any], now: float) -> bool:
    """Whether the sender of a request stopped waiting for it before `now`.

    A request without `expires_at`, from an older `lab`, never expires.
    """
    expires_at = body.get("expires_at")
    return expires_at is not None and now > expires_at


def holds_to_release(
    leases: Mapping[int, Lease],
    gpus: Collection[int] | None,
    hold_id: str | None,
) -> list[int]:
    """GPUs whose hold a release request covers.

    Args:
        leases: This user's leases on the node, by GPU index.
        gpus: Only these GPUs (empty or None = any).
        hold_id: Only this hold (empty or None = any).
    """
    return [
        g
        for g, lz in leases.items()
        if lz.state is LeaseState.HELD
        and (not gpus or g in gpus)
        and (not hold_id or lz.hold_id == hold_id)
    ]


def cancel_targets(
    runners: Mapping[int, tuple[str, str, int]],
    leases: Mapping[int, Lease],
    run_set_id: str,
    jobkey: str = "",
    packed: Mapping[int, Sequence[Lease]] | None = None,
) -> list[tuple[int, str]]:
    """Runners a cancel of `run_set_id` (or one of its jobs) covers.

    Args:
        runners: `(run_set_id, jobkey, cpus)` per tracked runner PID.
        leases: This user's leases on the node; their JOB entries name
            runners that are no longer tracked.
        run_set_id: The run-set to cancel.
        jobkey: Only this job ('' = every job of the run-set).
        packed: This user's packed JOB leases per GPU, used as `leases`.

    Returns:
        `(pid, jobkey)` per runner, sorted by PID.
    """
    targets = {
        pid: key
        for pid, (rs, key, _cpus) in runners.items()
        if rs == run_set_id and (not jobkey or key == jobkey)
    }
    every = itertools.chain(
        leases.values(), *(packed.values() if packed else ())
    )
    for pid, key in job_lease_pids(every, run_set_id, jobkey):
        targets.setdefault(pid, key)
    return sorted(targets.items())


def withdraw_targets(
    states: Mapping[str, JobState], jobkey: str = ""
) -> list[str]:
    """Jobs a cancel ends before they start: the pending ones.

    Running jobs are left to their runners' labd; done, failed and
    blocked jobs have ended.

    Args:
        states: Derived state per jobkey of the run-set.
        jobkey: Only this job ('' = every job of the run-set).

    Returns:
        The jobkeys, sorted.
    """
    return sorted(
        k
        for k, s in states.items()
        if s is JobState.PENDING and (not jobkey or k == jobkey)
    )

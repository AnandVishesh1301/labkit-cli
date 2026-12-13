"""Choose GPUs for a job or hold under the node policy.

Rules: only `gpus` (never `forbidden` unless explicitly
allowed), free GPUs, or with `share` also GPUs of other users that have the
needed memory unused, contiguous lowest-first, `prefer` filled first, free
before shared, NVLink-group aligned when possible, `max_gpus` cap on the GPUs
of jobs + holds. A packable job (one GPU, stated memory) may also join a GPU
that carries only packed jobs of this user, below `max_jobs_per_gpu` and when
its memory is unused there; such GPUs are filled before a fresh one is taken.
A borrowing job takes free `lendable` GPUs only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from labkit.domain.fleet import GpuSample, GpuState, NodePolicy
from labkit.domain.leases import Lease, LeaseState


@dataclass(frozen=True)
class GpuRequest:
    """What a job or hold asks for on one node.

    Attributes:
        count: Number of GPUs (ignored when `explicit` is set).
        explicit: Exact GPU indices requested.
        use_held: May take over this user's HELD GPUs.
        hold_label: Only take over holds with this label ('' = any).
        allow_forbidden: Explicit per-request user override of `forbidden`.
        share: May also use GPUs other users occupy (co-location) when at
            least `need_mib` of their memory is unused and their
            utilization is at most `max_util_pct`.
        need_mib: Unused memory a shared GPU must have.
        max_util_pct: Utilization ceiling for a shared GPU.
        pack: A packable job: may join GPUs that carry only packed jobs of
            this user (one GPU only).
        pack_mib: Unused memory a GPU without other users must have for a
            packed job (its `gpu_mem_gb`); with other users there it needs
            `need_mib`, which includes the reserve, and `share`.
        borrow: Use the node's `lendable` GPUs instead of its `gpus`.
    """

    count: int = 1
    explicit: tuple[int, ...] | None = None
    use_held: bool = False
    hold_label: str = ""
    allow_forbidden: bool = False
    share: bool = False
    need_mib: int = 0
    max_util_pct: int = 100
    pack: bool = False
    pack_mib: int = 0
    borrow: bool = False


@dataclass(frozen=True)
class Allocation:
    """Result of an allocation attempt; `gpus` is empty when refused.

    Attributes:
        shared: The chosen GPUs that other users also occupy.
    """

    gpus: tuple[int, ...]
    from_holds: tuple[int, ...]
    reason: str = ""
    shared: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether GPUs were allocated."""
        return bool(self.gpus)


def _takeable_hold(lease: Lease | None, req: GpuRequest) -> bool:
    return (
        req.use_held
        and lease is not None
        and lease.state is LeaseState.HELD
        and (not req.hold_label or lease.label == req.hold_label)
    )


def _shareable(
    gpu: int,
    states: Mapping[int, GpuState],
    samples: Mapping[int, GpuSample],
    req: GpuRequest,
) -> bool:
    s = samples.get(gpu)
    return (
        req.share
        and states.get(gpu) in (GpuState.FOREIGN, GpuState.BUSY_UNKNOWN)
        and s is not None
        and s.readable
        and s.free_mib >= req.need_mib
        and s.util_pct <= req.max_util_pct
    )


@dataclass(frozen=True)
class Packing:
    """This user's packed jobs on a node, as the allocator needs them.

    Attributes:
        jobs: Number of packed jobs per GPU (GPUs without any are absent).
        loading_mib: Memory of packed jobs still loading per GPU, which
            nvidia-smi does not show yet.
    """

    jobs: Mapping[int, int] = field(default_factory=dict)
    loading_mib: Mapping[int, int] = field(default_factory=dict)


NO_PACKING = Packing()


def _packed_fits(
    gpu: int,
    states: Mapping[int, GpuState],
    samples: Mapping[int, GpuSample],
    req: GpuRequest,
    pk: Packing,
    cap: int,
) -> bool:
    """Whether a packed job may start on `gpu` next to its packed jobs, if any.

    The GPU's unused memory, less what its loading jobs will take, must
    hold the job; next to other users it must also leave the reserve and
    the job must allow sharing.
    """
    if pk.jobs.get(gpu, 0) >= cap:
        return False
    s = samples.get(gpu)
    if s is None or not s.readable:
        return False
    foreign = states.get(gpu) is GpuState.FOREIGN
    if foreign and not req.share:
        return False
    need = req.need_mib if foreign else req.pack_mib
    return s.free_mib - pk.loading_mib.get(gpu, 0) >= need


def _eligible(
    gpu: int,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    samples: Mapping[int, GpuSample],
    req: GpuRequest,
    pk: Packing = NO_PACKING,
    cap: int = 1,
) -> bool:
    lease = leases.get(gpu)
    if _takeable_hold(lease, req):  # a hold may sit next to other users
        return states.get(gpu) in (GpuState.MINE, GpuState.FOREIGN)
    if lease is not None:
        return False
    if gpu in pk.jobs:
        return req.pack and _packed_fits(gpu, states, samples, req, pk, cap)
    if req.pack and states.get(gpu) is GpuState.FREE:
        return _packed_fits(gpu, states, samples, req, pk, cap)
    return states.get(gpu) is GpuState.FREE or _shareable(
        gpu, states, samples, req
    )


def _aligned(window: Sequence[int], groups: Sequence[Sequence[int]]) -> bool:
    return any(set(window) <= set(g) for g in groups)


def allocate(
    policy: NodePolicy,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    req: GpuRequest,
    samples: Mapping[int, GpuSample] | None = None,
    packing: Packing = NO_PACKING,
) -> Allocation:
    """Pick GPUs for `req`, or explain why none can be given.

    Args:
        policy: The node's policy.
        states: Current classification per GPU index.
        leases: This user's leases on the node, by GPU index (packed jobs
            are in `packing` instead).
        req: The request.
        samples: Latest reading per GPU index (needed for `req.share` and
            `req.pack`).
        packing: This user's packed jobs on the node.

    Returns:
        The chosen GPUs (and which of them come from holds), or an empty
        allocation with a reason.
    """
    usable = sorted(policy.lendable if req.borrow else policy.gpus)
    if req.allow_forbidden:
        usable = sorted(set(usable) | set(policy.forbidden))
    n = len(req.explicit) if req.explicit else req.count
    if n < 1:
        return Allocation((), (), "count must be >= 1")

    if req.explicit:
        bad = [g for g in req.explicit if g not in usable]
        if bad:
            return Allocation(
                (), (), f"gpus {bad} not allowed on {policy.name}"
            )
        windows: list[tuple[int, ...]] = [tuple(sorted(req.explicit))]
    else:
        windows = [tuple(usable[i : i + n]) for i in range(len(usable) - n + 1)]
    prefer = set(policy.prefer)
    smp = samples or {}

    def shared(w: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            g
            for g in w
            if (
                states.get(g) is GpuState.FOREIGN
                if g in packing.jobs
                else states.get(g) is not GpuState.FREE
            )
            and not _takeable_hold(leases.get(g), req)
        )

    def rank(w: tuple[int, ...]) -> tuple[int, int, int, int, int, int]:
        fresh = sum(g not in packing.jobs for g in w) if req.pack else 0
        held = sum(_takeable_hold(leases.get(g), req) for g in w)
        nonpref = sum(g not in prefer for g in w)
        aligned = 0 if n == 1 or _aligned(w, policy.nvlink_groups) else 1
        return (fresh, nonpref, -held, len(shared(w)), aligned, w[0])

    cap = policy.max_jobs_per_gpu
    for w in sorted(windows, key=rank):
        if not all(
            _eligible(g, states, leases, smp, req, packing, cap) for g in w
        ):
            continue
        from_holds = tuple(g for g in w if _takeable_hold(leases.get(g), req))
        if policy.max_gpus is not None:
            mine = len(leases) + len(packing.jobs)
            added = sum(
                g not in from_holds and g not in packing.jobs for g in w
            )
            if mine + added > policy.max_gpus:
                return Allocation(
                    (), (), f"cap max_gpus={policy.max_gpus} on {policy.name}"
                )
        return Allocation(w, from_holds, shared=shared(w))
    if req.explicit:
        why = "; ".join(
            _why(g, states, leases, smp, req, packing, cap)
            for g in req.explicit
            if not _eligible(g, states, leases, smp, req, packing, cap)
        )
        return Allocation((), (), f"{policy.name}: {why}")
    return Allocation(
        (), (), f"no {n} contiguous eligible gpus on {policy.name}"
    )


def _why(
    gpu: int,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    samples: Mapping[int, GpuSample],
    req: GpuRequest,
    pk: Packing = NO_PACKING,
    cap: int = 1,
) -> str:
    lease = leases.get(gpu)
    if lease is not None:
        return f"gpu {gpu} already mine ({lease.state})"
    st, s = states.get(gpu), samples.get(gpu)
    jobs = pk.jobs.get(gpu, 0)
    if jobs and not req.pack:
        return f"gpu {gpu} already mine ({jobs} packed jobs)"
    if req.pack and (jobs or st is GpuState.FREE):
        if jobs >= cap:
            return f"gpu {gpu} has {jobs} jobs (max_jobs_per_gpu={cap})"
        if s is None or not s.readable:
            return f"gpu {gpu} has no reading"
        if st is GpuState.FOREIGN and not req.share:
            return f"gpu {gpu} is foreign (sharing off)"
        need = req.need_mib if st is GpuState.FOREIGN else req.pack_mib
        unused = s.free_mib - pk.loading_mib.get(gpu, 0)
        return (
            f"gpu {gpu} has {unused / 1024:.1f} GiB unused (loading jobs "
            f"counted), needs {need / 1024:.1f}"
        )
    if not req.share or st not in (GpuState.FOREIGN, GpuState.BUSY_UNKNOWN):
        return f"gpu {gpu} is {st}" + ("" if req.share else " (sharing off)")
    if s is None or not s.readable:
        return f"gpu {gpu} has no reading"
    if s.free_mib < req.need_mib:
        return (
            f"gpu {gpu} has {s.free_mib / 1024:.1f} GiB unused, "
            f"needs {req.need_mib / 1024:.1f} (mem + reserve)"
        )
    return f"gpu {gpu} util {s.util_pct}% > {req.max_util_pct}%"

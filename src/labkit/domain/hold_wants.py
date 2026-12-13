"""Pending hold requests: GPUs to hold as soon as they qualify."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from labkit.domain.allocate import NO_PACKING, GpuRequest, Packing, allocate
from labkit.domain.fleet import Defaults, GpuSample, GpuState, NodePolicy
from labkit.domain.leases import Lease, LeaseError, new_hold
from labkit.domain.schedule import HoldRequestError, hold_spec

PENDING_MAX_H = 72.0


@dataclass(frozen=True)
class HoldWant:
    """An open request to hold GPUs of one node as they qualify.

    Attributes:
        gpus: The GPUs wanted, when the request names them.
        count: How many GPUs are wanted.
        share: May hold GPUs other users occupy.
        ttl_h: Time limit of each hold, counted from its grant.
        created_at: Server time the request was accepted.
        deadline: Server time at which the request closes.
        granted: GPUs held for the request so far.
    """

    hold_id: str
    label: str
    gpus: tuple[int, ...] | None
    count: int
    mem_gb: float
    reserve_gb: float
    max_util: int
    share: bool
    allow_forbidden: bool
    ttl_h: float
    created_at: float
    deadline: float
    granted: tuple[int, ...] = ()

    @property
    def remaining(self) -> tuple[int, ...] | int:
        """The named GPUs not granted yet, or how many more of any."""
        if self.gpus is None:
            return self.count - len(self.granted)
        return tuple(g for g in self.gpus if g not in self.granted)

    @property
    def request(self) -> GpuRequest:
        """What one more GPU of the request asks the allocator for."""
        return GpuRequest(
            allow_forbidden=self.allow_forbidden,
            share=self.share,
            need_mib=int((self.mem_gb + self.reserve_gb) * 1024),
            max_util_pct=self.max_util,
        )

    @property
    def criteria(self) -> dict[str, Any]:
        """What a GPU must offer and what each hold on it is like."""
        return {
            "mem_gb": self.mem_gb,
            "reserve_gb": self.reserve_gb,
            "max_util": self.max_util,
            "free_only": not self.share,
            "allow_forbidden": self.allow_forbidden,
            "ttl_h": self.ttl_h,
        }


def want_from_json(d: Mapping[str, Any]) -> HoldWant:
    """Rebuild a request from `dataclasses.asdict` output read as JSON."""
    gpus = None if d["gpus"] is None else tuple(d["gpus"])
    return HoldWant(**{**d, "gpus": gpus, "granted": tuple(d["granted"])})


def want_lease(want: HoldWant, gpu: int, shared: bool, now: float) -> Lease:
    """The HELD lease of a GPU granted to the request at `now`."""
    return new_hold(
        gpu,
        want.hold_id,
        want.label,
        want.mem_gb,
        now + want.ttl_h * 3600,
        reserve_gb=want.reserve_gb,
        shared=shared,
    )


def new_want(
    body: Mapping[str, Any],
    defaults: Defaults,
    policy: NodePolicy,
    hold_id: str,
    now: float,
) -> HoldWant:
    """Open the request a hold request body with `pending_h` describes.

    Raises:
        HoldRequestError: `pending_h` is not in (0, PENDING_MAX_H], or the
            request could not be met even with every GPU of the node idle.
    """
    pending_h = float(body["pending_h"])
    if not 0 < pending_h <= PENDING_MAX_H:
        raise HoldRequestError(f"pending_h must be > 0 and <= {PENDING_MAX_H}")
    spec = hold_spec(body, defaults)
    req = spec.request
    idle = dict.fromkeys((*policy.gpus, *policy.forbidden), GpuState.FREE)
    fit = allocate(policy, idle, {}, req)
    if not fit.ok:
        raise HoldRequestError(fit.reason)
    gpus = tuple(sorted(set(req.explicit))) if req.explicit else None
    want = HoldWant(
        hold_id=hold_id,
        label=body.get("label", ""),
        gpus=gpus,
        count=len(gpus) if gpus else req.count,
        mem_gb=spec.mem_gb,
        reserve_gb=spec.reserve_gb,
        max_util=req.max_util_pct,
        share=req.share,
        allow_forbidden=req.allow_forbidden,
        ttl_h=spec.ttl_h,
        created_at=now,
        deadline=now + pending_h * 3600,
    )
    try:
        want_lease(want, fit.gpus[0], shared=False, now=now)
    except LeaseError as err:
        raise HoldRequestError(str(err)) from err
    return want


def want_expired(want: HoldWant, now: float) -> bool:
    """Whether the request is past its deadline."""
    return now >= want.deadline


def qualifying_gpus(
    want: HoldWant,
    policy: NodePolicy,
    states: Mapping[int, GpuState],
    leases: Mapping[int, Lease],
    samples: Mapping[int, GpuSample],
    reserved: Collection[int] = (),
    packing: Packing = NO_PACKING,
) -> dict[int, bool]:
    """GPUs the request could hold now, most preferred first.

    The order is the allocator's for a single GPU. `max_gpus` is left to
    `grants`.

    Args:
        want: The request.
        policy: The node's policy.
        states: Current classification per GPU index.
        leases: This user's leases on the node, by GPU index.
        samples: Latest reading per GPU index.
        reserved: GPUs kept for a waiting job; never held.
        packing: This user's packed jobs on the node; their GPUs are never
            held.

    Returns:
        Per GPU, whether other users occupy it.
    """
    uncapped = replace(policy, max_gpus=None)
    view = {**states, **dict.fromkeys(reserved, GpuState.MINE)}
    out: dict[int, bool] = {}
    if want.gpus is not None:
        for g in want.gpus:
            if g in want.granted:
                continue
            one = replace(want.request, explicit=(g,))
            alloc = allocate(uncapped, view, leases, one, samples, packing)
            if alloc.ok:
                out[g] = bool(alloc.shared)
        return out
    while (
        alloc := allocate(
            uncapped, view, leases, want.request, samples, packing
        )
    ).ok:
        (g,) = alloc.gpus
        out[g] = bool(alloc.shared)
        view[g] = GpuState.MINE
    return out


def grants(
    want: HoldWant,
    qualifying: Iterable[int],
    before: Collection[int],
    policy: NodePolicy,
    leased: int,
) -> tuple[int, ...]:
    """GPUs to hold for the request in this pass.

    Args:
        want: The request.
        qualifying: GPUs that qualify now, most preferred first.
        before: GPUs that qualified for it on the previous pass.
        policy: The node's policy.
        leased: GPUs this user's holds and jobs use on the node.
    """
    room = want.count - len(want.granted)
    if policy.max_gpus is not None:
        room = min(room, policy.max_gpus - leased)
    ready = [g for g in qualifying if g in before]
    return tuple(ready[: max(room, 0)])

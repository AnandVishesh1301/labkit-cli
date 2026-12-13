"""Fleet registry model: nodes, per-node GPU policy, and GPU snapshots."""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


class FleetConfigError(ValueError):
    """Raised when the fleet registry is inconsistent."""


@dataclass(frozen=True)
class Defaults:
    """Fleet-wide policy defaults (`defaults:` in the fleet file).

    Attributes:
        max_jobs_per_gpu: Most packable jobs of this user on one GPU
            (1 = no packing); a node may override it.
        pack_warmup_s: Seconds a packed job's `gpu_mem_gb` counts as taken
            on its GPU, on top of what nvidia-smi shows, while it loads.
    """

    free_mem_mib: int = 1024
    free_util_pct: int = 5
    sample_gap_s: float = 3.0
    max_cpu_threads: int = 32
    job_nice: int = 10
    min_free_disk_gb: int = 5
    heavy_outputs: bool = True
    hold_ttl_default_h: float = 6.0
    hold_ttl_max_h: float = 24.0
    hold_share_reserve_gb: float = 8.0
    max_jobs_per_gpu: int = 1
    pack_warmup_s: float = 300.0

    def __post_init__(self) -> None:
        if self.pack_warmup_s < 0:
            raise FleetConfigError("defaults: negative pack_warmup_s")


@dataclass(frozen=True)
class NodePolicy:
    """One node's facts and policy.

    Attributes:
        gpus: Usable GPU indices; nothing else is ever considered.
        prefer: Filled first; the rest of `gpus` only when these are used.
        forbidden: Never used, even when free.
        max_gpus: Cap on the GPUs this user's jobs + holds use; None means
            no cap.
        local: Node-local persistent dir for heavy artifacts; None if absent.
        max_jobs_per_gpu: Most packable jobs of this user on one GPU.
        lendable: Forbidden GPUs that jobs with `borrow` may use while no
            other user does; such a job yields when another user arrives.
    """

    name: str
    pathns: str
    gpu_model: str
    vram_gb: int
    gpus: tuple[int, ...]
    prefer: tuple[int, ...]
    forbidden: tuple[int, ...]
    nvlink_groups: tuple[tuple[int, ...], ...]
    max_gpus: int | None
    local: str | None
    max_cpu_threads: int
    min_free_disk_gb: int
    heavy_outputs: bool
    max_jobs_per_gpu: int = 1
    lendable: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if set(self.gpus) & set(self.forbidden):
            raise FleetConfigError(f"{self.name}: gpus overlap forbidden")
        if not set(self.lendable) <= set(self.forbidden):
            raise FleetConfigError(
                f"{self.name}: lendable not within forbidden"
            )
        if not set(self.prefer) <= set(self.gpus):
            raise FleetConfigError(f"{self.name}: prefer not within gpus")
        if self.max_gpus is not None and self.max_gpus < 0:
            raise FleetConfigError(f"{self.name}: negative max_gpus")
        if self.max_jobs_per_gpu < 1:
            raise FleetConfigError(f"{self.name}: max_jobs_per_gpu < 1")


@dataclass(frozen=True)
class Fleet:
    """The whole registry."""

    defaults: Defaults
    nodes: Mapping[str, NodePolicy]

    def node(self, name: str) -> NodePolicy:
        """Return the policy for `name`, raising on unknown nodes."""
        try:
            return self.nodes[name]
        except KeyError as err:
            raise FleetConfigError(f"unknown node {name!r}") from err


def build_fleet(raw: Mapping[str, Any]) -> Fleet:
    """Build a validated Fleet from the parsed fleet file."""
    try:
        d = Defaults(**(raw.get("defaults") or {}))
    except TypeError as err:
        raise FleetConfigError(f"defaults: {err}") from err
    nodes: dict[str, NodePolicy] = {}
    for name, n in raw["nodes"].items():
        try:
            nodes[name] = NodePolicy(
                name=name,
                pathns=n["pathns"],
                gpu_model=n["gpu_model"],
                vram_gb=int(n["vram_gb"]),
                gpus=tuple(n["gpus"]),
                prefer=tuple(n.get("prefer", n["gpus"])),
                forbidden=tuple(n.get("forbidden", ())),
                nvlink_groups=tuple(
                    tuple(g) for g in n.get("nvlink_groups", ())
                ),
                max_gpus=n.get("max_gpus"),
                local=n.get("local"),
                max_cpu_threads=int(
                    n.get("max_cpu_threads", d.max_cpu_threads)
                ),
                min_free_disk_gb=int(
                    n.get("min_free_disk_gb", d.min_free_disk_gb)
                ),
                heavy_outputs=bool(n.get("heavy_outputs", d.heavy_outputs)),
                max_jobs_per_gpu=int(
                    n.get("max_jobs_per_gpu", d.max_jobs_per_gpu)
                ),
                lendable=tuple(n.get("lendable", ())),
            )
        except KeyError as err:
            raise FleetConfigError(f"node {name}: missing {err}") from err
        except TypeError as err:
            raise FleetConfigError(f"node {name}: {err}") from err
    return Fleet(defaults=d, nodes=nodes)


class GpuState(enum.StrEnum):
    """Occupancy of one GPU from this user's point of view."""

    FREE = "free"
    MINE = "mine"
    FOREIGN = "foreign"
    BUSY_UNKNOWN = "busy_unknown"


@dataclass(frozen=True)
class GpuSample:
    """One nvidia-smi reading of one GPU.

    Attributes:
        owners: Username per compute process; None marks a PID that is not
            visible on this host (treated as foreign).
        pids: Compute-process PIDs, aligned with `owners`.
        readable: False when nvidia-smi gave no number for memory or
            utilization; those fields are then 0.
    """

    index: int
    uuid: str
    mem_used_mib: int
    mem_total_mib: int
    util_pct: int
    owners: tuple[str | None, ...] = field(default_factory=tuple)
    pids: tuple[int, ...] = field(default_factory=tuple)
    readable: bool = True

    @property
    def free_mib(self) -> int:
        """Unused memory of the GPU."""
        return self.mem_total_mib - self.mem_used_mib


def classify_gpu(
    samples: Sequence[GpuSample], user: str, defaults: Defaults
) -> GpuState:
    """Classify one GPU from consecutive samples of it.

    FREE needs every sample to be readable, process-free and under the
    memory and utilization thresholds. Any process of another (or
    invisible) user makes it FOREIGN; only this user's processes make it
    MINE.
    """
    if not samples:
        raise ValueError("no samples")
    owners = {o for s in samples for o in s.owners}
    if any(o != user for o in owners):
        return GpuState.FOREIGN
    if owners:
        return GpuState.MINE
    quiet = all(
        s.readable
        and s.mem_used_mib < defaults.free_mem_mib
        and s.util_pct < defaults.free_util_pct
        for s in samples
    )
    return GpuState.FREE if quiet else GpuState.BUSY_UNKNOWN


def others_present(samples: Sequence[GpuSample], user: str) -> int:
    """Other users' compute processes that every sample of one GPU shows.

    Returns:
        The fewest such processes in any one sample: 0 unless each sample
        has at least one. A process not visible on this host counts as
        another user's, as in `classify_gpu`.
    """
    if not samples:
        raise ValueError("no samples")
    return min(sum(o != user for o in s.owners) for s in samples)

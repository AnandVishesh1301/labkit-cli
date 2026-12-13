"""Job model, exit-code contract, derived job state and retry policy.

Job state is never stored; it is derived from which queue files exist:
no claim and no result = pending, claim only = running, result =
done/failed. A result always wins.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

EXIT_OK = 0
EXIT_GATE = 2  # gate/contract failure: never retried, dependents blocked
EXIT_RETRY = 75  # EX_TEMPFAIL: GPU contended / admission failed; requeue
EXIT_CANCELLED = -15
EXIT_YIELDED = -10  # the job stopped to give its GPUs back; requeue
EXIT_TIME_LIMIT = 124  # the runner ended the attempt at its time limit
EXIT_LOST = 137  # the runner died, or its node was taken over
CANCEL_GRACE_S = 60.0  # SIGTERM to SIGKILL, for a cancel and a time limit
MAX_TEMPFAIL_RETRIES = 20


@dataclass(frozen=True)
class Requirements:
    """Resources one job needs.

    Attributes:
        gpus: GPU count (0 = CPU-only job).
        min_vram_gb: Minimum total VRAM per GPU.
        gpu_models: Allowed `gpu_model` values (empty = any).
        cpus: CPU threads (counted against the node's CPU budget).
        mem_gb: Host RAM estimate (recorded, not enforced).
        nodes: Allowed node names (empty = any).
        heavy: Writes heavy artifacts; needs a node with heavy_outputs.
        use_held: May take over this user's held GPUs.
        hold_label: Only take over holds with this label.
        rehold: Give the GPUs back to their hold afterwards.
        explicit_gpus: Exact GPU indices (requires exactly one node).
        allow_forbidden: Explicit user override for forbidden GPUs.
        share: May also start on GPUs other users occupy when `gpu_mem_gb`
            (plus the fleet's share reserve) of their memory is unused.
        gpu_mem_gb: GPU memory the job needs per GPU (required with share).
            A one-GPU job that states it is packable (see `packable`).
        borrow: Runs only on the nodes' `lendable` GPUs, while no other
            user does, and yields them when another user arrives.
    """

    gpus: int = 0
    min_vram_gb: int = 0
    gpu_models: tuple[str, ...] = ()
    cpus: int = 1
    mem_gb: float = 4.0
    nodes: tuple[str, ...] = ()
    heavy: bool = False
    use_held: bool = False
    hold_label: str = ""
    rehold: bool = False
    explicit_gpus: tuple[int, ...] = ()
    allow_forbidden: bool = False
    share: bool = False
    gpu_mem_gb: float = 0.0
    borrow: bool = False

    def __post_init__(self) -> None:
        if self.gpus < 0 or self.cpus < 1:
            raise ValueError("gpus must be >= 0 and cpus >= 1")
        if self.share and (self.gpus < 1 or self.gpu_mem_gb <= 0):
            raise ValueError("share needs gpus >= 1 and gpu_mem_gb > 0")
        if self.explicit_gpus and len(self.nodes) != 1:
            raise ValueError("explicit_gpus needs exactly one node")
        if self.explicit_gpus and len(self.explicit_gpus) != self.gpus:
            raise ValueError("explicit_gpus length must equal gpus")
        if self.borrow and self.gpus < 1:
            raise ValueError("borrow needs gpus >= 1")
        if self.borrow and (
            self.share or self.use_held or self.rehold or self.allow_forbidden
        ):
            raise ValueError(
                "borrow excludes share, use_held, rehold and allow_forbidden"
            )

    @property
    def packable(self) -> bool:
        """Whether the job may share its GPU with other packable jobs of yours.

        It must use one GPU, state its memory need (`gpu_mem_gb`), not take
        a held GPU and not borrow. A job whose size is unknown keeps a whole
        GPU.
        """
        return (
            self.gpus == 1
            and self.gpu_mem_gb > 0
            and not self.use_held
            and not self.borrow
        )

    def job_env(self) -> dict[str, str]:
        """Env the job reads to size itself (`LAB_GPU_MEM_GB` when set)."""
        if self.gpu_mem_gb > 0:
            return {"LAB_GPU_MEM_GB": f"{self.gpu_mem_gb:g}"}
        return {}


@dataclass(frozen=True)
class Job:
    """One unit of work in a run-set queue.

    Attributes:
        argv: Command, run with `cwd` (the code pin) as working dir.
        env: Extra environment for the job.
        deps: Jobkeys that must finish with rc 0 first.
        time_limit_h: Hours after which the runner ends an attempt (None =
            no limit).
        stall_after_min: Minutes without log output after which the runner
            reports the job as stalled (None = never).
    """

    jobkey: str
    run_set_id: str
    stage: str
    argv: tuple[str, ...]
    cwd: str
    env: Mapping[str, str] = field(default_factory=dict)
    requirements: Requirements = field(default_factory=Requirements)
    deps: tuple[str, ...] = ()
    max_attempts: int = 3
    time_limit_h: float | None = None
    stall_after_min: float | None = None

    def to_json(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict; unset options are left out."""
        d = asdict(self)
        d["env"] = dict(self.env)
        r = d["requirements"]
        for k in ("share", "gpu_mem_gb", "borrow"):
            if not r[k]:
                del r[k]
        for k in ("time_limit_h", "stall_after_min"):
            if d[k] is None:
                del d[k]
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Job:
        """Inverse of `to_json`."""
        r = dict(d["requirements"])
        for k in ("gpu_models", "nodes", "explicit_gpus"):
            r[k] = tuple(r.get(k, ()))
        return cls(
            jobkey=d["jobkey"],
            run_set_id=d["run_set_id"],
            stage=d["stage"],
            argv=tuple(d["argv"]),
            cwd=d["cwd"],
            env=dict(d.get("env", {})),
            requirements=Requirements(**r),
            deps=tuple(d.get("deps", ())),
            max_attempts=int(d.get("max_attempts", 3)),
            time_limit_h=d.get("time_limit_h"),
            stall_after_min=d.get("stall_after_min"),
        )


class JobState(enum.StrEnum):
    """Derived state of a job."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"


def job_state(
    has_claim: bool,
    result_rc: int | None,
    deps_rcs: Sequence[int | None],
    chain_blocked: bool = False,
) -> JobState:
    """Derive a job's state; a result always wins over a claim.

    Args:
        has_claim: A node has claimed the job.
        result_rc: Exit code of its final result (None = no result).
        deps_rcs: Result codes of its dependencies (None = unfinished).
        chain_blocked: A run-set its run-set waits for blocks it.
    """
    if result_rc is not None:
        return JobState.DONE if result_rc == EXIT_OK else JobState.FAILED
    if has_claim:
        return JobState.RUNNING
    if chain_blocked or any(
        rc is not None and rc != EXIT_OK for rc in deps_rcs
    ):
        return JobState.BLOCKED
    return JobState.PENDING


OUTCOMES = (JobState.DONE, JobState.FAILED, JobState.BLOCKED)


def outcome_counts(summary: Mapping[str, int]) -> dict[str, int] | None:
    """Count the jobs of an ended run-set per outcome.

    Args:
        summary: Jobs per `JobState` value.

    Returns:
        Done, failed and blocked jobs, or None while a job is pending or
        running.
    """
    if summary[JobState.PENDING] or summary[JobState.RUNNING]:
        return None
    return {s.value: summary[s] for s in OUTCOMES}


def deps_satisfied(deps_rcs: Sequence[int | None]) -> bool:
    """True when every dependency finished with rc 0."""
    return all(rc == EXIT_OK for rc in deps_rcs)


class RetryDecision(enum.StrEnum):
    """What to do after a job attempt ends."""

    FINAL = "final"
    RETRY = "retry"
    RETRY_TEMPFAIL = "retry_tempfail"
    RETRY_YIELD = "retry_yield"


def retry_decision(
    rc: int, attempt: int, max_attempts: int, tempfails: int
) -> RetryDecision:
    """Decide whether a finished attempt is final.

    rc 0, the gate code 2 and cancellation are always final. A yield is
    always requeued without consuming an attempt. rc 75 is retried up to
    MAX_TEMPFAIL_RETRIES without consuming an attempt; other failures are
    retried until `max_attempts` attempts were made.
    """
    if rc in (EXIT_OK, EXIT_GATE, EXIT_CANCELLED):
        return RetryDecision.FINAL
    if rc == EXIT_YIELDED:
        return RetryDecision.RETRY_YIELD
    if rc == EXIT_RETRY:
        if tempfails < MAX_TEMPFAIL_RETRIES:
            return RetryDecision.RETRY_TEMPFAIL
        return RetryDecision.FINAL
    return (
        RetryDecision.RETRY if attempt < max_attempts else RetryDecision.FINAL
    )


def backoff_s(attempt: int, base: float = 60.0, cap: float = 900.0) -> float:
    """Exponential backoff before the next attempt."""
    return min(cap, base * 2 ** max(0, attempt - 1))

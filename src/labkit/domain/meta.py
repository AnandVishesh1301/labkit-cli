"""Scheduling settings of a queued run-set: priority, caps and chaining."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from labkit.domain.jobs import JobState
from labkit.domain.runset import validate_run_set_id

RUN_SET_SCOPE = "run_set"


def stage_scope(stage: str) -> str:
    """Name of the cap that counts the running jobs of one stage."""
    return f"stage.{stage}"


@dataclass(frozen=True)
class After:
    """A run-set that must end before another one starts.

    Attributes:
        run_set: The run-set waited for.
        any_outcome: Its failed or blocked jobs do not block the waiting
            run-set.
    """

    run_set: str
    any_outcome: bool = False

    @property
    def text(self) -> str:
        """The `<run_set>[:any]` form `parse_after` reads."""
        return f"{self.run_set}:any" if self.any_outcome else self.run_set


def parse_after(text: str) -> After:
    """Parse `<run_set>[:any]`.

    Raises:
        ValueError: The run-set id or the condition is malformed.
    """
    run_set, colon, condition = text.partition(":")
    validate_run_set_id(run_set)
    if colon and condition != "any":
        raise ValueError(f"bad condition in {text!r}; want <run_set>[:any]")
    return After(run_set, bool(colon))


@dataclass(frozen=True)
class RunSetMeta:
    """Scheduling settings of a run-set.

    The defaults are those of a run-set without `meta.json`.

    Attributes:
        submitted_at: Bus server time of the first submit.
        priority: Higher runs first.
        max_running: Most jobs of the run-set running at once, on all nodes
            (None = no cap).
        stage_max_running: The same cap per stage name.
        after: Run-sets that must end before this one starts.
    """

    submitted_at: float = 0.0
    priority: int = 0
    max_running: int | None = None
    stage_max_running: Mapping[str, int] = field(default_factory=dict)
    after: tuple[After, ...] = ()

    def to_json(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "submitted_at": self.submitted_at,
            "priority": self.priority,
            "max_running": self.max_running,
            "stage_max_running": dict(self.stage_max_running),
            "after": [a.text for a in self.after],
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> RunSetMeta:
        """Inverse of `to_json`; missing keys take the defaults."""
        return cls(
            submitted_at=float(d.get("submitted_at", 0.0)),
            priority=int(d.get("priority", 0)),
            max_running=d.get("max_running"),
            stage_max_running=dict(d.get("stage_max_running", {})),
            after=tuple(parse_after(t) for t in d.get("after", ())),
        )

    def with_override(self, override: Mapping[str, Any]) -> RunSetMeta:
        """Apply the settings changed after the submit.

        Args:
            override: Optional `priority`, `max_running` and
                `stage_max_running`; a cap of 0 removes the cap.
        """
        stages = {
            **self.stage_max_running,
            **override.get("stage_max_running", {}),
        }
        return replace(
            self,
            priority=override.get("priority", self.priority),
            max_running=override.get("max_running", self.max_running) or None,
            stage_max_running={s: n for s, n in stages.items() if n},
        )

    def caps(self, stage: str) -> dict[str, int]:
        """Caps that count a job of `stage`, by scope name."""
        caps = {}
        if self.max_running:
            caps[RUN_SET_SCOPE] = self.max_running
        if stage in self.stage_max_running:
            caps[stage_scope(stage)] = self.stage_max_running[stage]
        return caps


@dataclass(frozen=True)
class ChainGate:
    """Whether the run-sets a run-set waits for let its jobs start.

    Attributes:
        blocked: A run-set it needs to succeed has a failed or blocked job.
        reason: Why its jobs cannot start ('' = they can).
    """

    blocked: bool = False
    reason: str = ""


def chain_gate(
    after: Sequence[After], summaries: Mapping[str, Mapping[str, int]]
) -> ChainGate:
    """Decide whether a run-set's jobs may start, given what it waits for.

    A run-set waited for holds the jobs back while one of its own jobs is
    pending or running. Unless it was named with `:any`, a failed or blocked
    job in it blocks them, so a failure carries along a chain A -> B -> C.

    Args:
        after: The run-sets waited for.
        summaries: Jobs per `JobState` value of each of them.
    """
    waiting = ""
    for a in after:
        s = summaries[a.run_set]
        failed, blocked = s[JobState.FAILED], s[JobState.BLOCKED]
        if not a.any_outcome and (failed or blocked):
            return ChainGate(
                True, f"after {a.run_set}: {failed} failed, {blocked} blocked"
            )
        pending, running = s[JobState.PENDING], s[JobState.RUNNING]
        if not waiting and (pending or running):
            waiting = f"after {a.run_set}: {pending} pending, {running} running"
    return ChainGate(False, waiting)


def archive_refusal(
    run_set_id: str,
    ended: bool,
    open_jobs: bool,
    live_claims: Sequence[str],
    waited_for_by: Sequence[str],
) -> str:
    """Why a run-set may not move to the archive ('' = it may).

    Args:
        run_set_id: The run-set.
        ended: It carries the end marker (`DONE`).
        open_jobs: One of its jobs is pending or running when its job files
            are read again.
        live_claims: Its claimed jobs that have no result.
        waited_for_by: Queued run-sets that name it in `after`.
    """
    if not ended:
        return f"{run_set_id} has not ended (no DONE marker)"
    if open_jobs:
        return f"{run_set_id} has pending or running jobs"
    if live_claims:
        return f"{run_set_id} has live claims: {', '.join(live_claims)}"
    if waited_for_by:
        return f"{', '.join(waited_for_by)} wait for {run_set_id}"
    return ""

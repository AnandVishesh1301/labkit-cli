"""Event records of the per-node event logs: kinds, build, merge, filter."""

from __future__ import annotations

import enum
import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any


class EventKind(enum.StrEnum):
    """What an event records."""

    JOB_STARTED = "job_started"
    JOB_FINISHED = "job_finished"
    JOB_RETRY = "job_retry"
    JOB_REQUEUED = "job_requeued"
    JOB_CANCELLED = "job_cancelled"
    JOB_YIELDED = "job_yielded"
    JOB_FAILED_FINAL = "job_failed_final"
    JOB_OOM_RETRY = "job_oom_retry"
    JOB_TIME_LIMIT = "job_time_limit"
    JOB_STALLED = "job_stalled"
    JOB_TAKEN_OVER = "job_taken_over"
    RUNNER_SUPERSEDED = "runner_superseded"
    NODE_SILENT = "node_silent"
    CANCEL_KILLED = "cancel_killed"
    HANDOFF_STARTED = "handoff_started"
    HANDOFF_DONE = "handoff_done"
    HANDOFF_TIMEOUT = "handoff_timeout"
    HOLD_STARTED = "hold_started"
    HOLD_SHRUNK = "hold_shrunk"
    HOLD_RELEASED = "hold_released"
    HOLD_EXPIRED = "hold_expired"
    HOLDER_DIED = "holder_died"
    HOLD_RESTORED = "hold_restored"
    HOLD_PENDING = "hold_pending"
    HOLD_GRANTED = "hold_granted"
    HOLD_PENDING_EXPIRED = "hold_pending_expired"
    HOLD_PENDING_CANCELLED = "hold_pending_cancelled"
    RUN_SET_PAUSED = "run_set_paused"
    RUN_SET_RESUMED = "run_set_resumed"
    RUN_SET_FINISHED = "run_set_finished"
    BREAKER_PAUSED = "breaker_paused"
    LOW_DISK = "low_disk"
    SMI_FAILED = "smi_failed"


LEVELS = ("INFO", "WARN", "ALERT")
_RECORD_KEYS = frozenset({"t", "host", "level", "kind", "msg"})


def event_record(
    t: float,
    host: str,
    kind: str,
    level: str = "INFO",
    msg: str = "",
    **fields: Any,
) -> dict[str, Any]:
    """Build one event record.

    Args:
        t: NFS server time of the event.
        host: Node the event happened on.
        kind: An `EventKind` value.
        level: One of `LEVELS`.
        msg: Text for a person; left out of the record when empty.
        **fields: Further keys of the record.
    """
    if level not in LEVELS:
        raise ValueError(f"unknown event level: {level!r}")
    rec = {"t": t, "host": host, "level": level, "kind": EventKind(kind).value}
    if msg:
        rec["msg"] = msg
    return {**rec, **fields}


def merge_events(
    per_node: Iterable[Iterable[Mapping[str, Any]]],
) -> list[Mapping[str, Any]]:
    """Merge nodes' records in time order; ties go by host, then log order."""
    return sorted(
        (ev for events in per_node for ev in events),
        key=lambda ev: (ev["t"], ev["host"]),
    )


def select_events(
    events: Iterable[Mapping[str, Any]],
    run_set: str | None = None,
    node: str | None = None,
    kinds: Collection[str] = (),
    min_level: str | None = None,
    since: float | None = None,
) -> Iterator[Mapping[str, Any]]:
    """Yield the events that pass every given filter.

    Args:
        events: Records to filter.
        run_set: Only events of this run-set.
        node: Only events of this host.
        kinds: Only these kinds (empty = any).
        min_level: Only this level and the more severe ones.
        since: Only events at or after this time.
    """
    floor = LEVELS.index(min_level) if min_level else 0
    for ev in events:
        if run_set is not None and ev.get("run_set") != run_set:
            continue
        if node is not None and ev["host"] != node:
            continue
        if kinds and ev["kind"] not in kinds:
            continue
        if LEVELS.index(ev["level"]) < floor:
            continue
        if since is not None and ev["t"] < since:
            continue
        yield ev


def since_time(text: str, now: float) -> float:
    """Time a `--since` value names.

    Args:
        text: Seconds before `now`, or an ISO 8601 time (local time when it
            has no UTC offset).
        now: Current time on the clock the events use.
    """
    try:
        return now - float(text)
    except ValueError:
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError as err:
            raise ValueError(f"not seconds or an ISO time: {text!r}") from err


def field_text(value: Any) -> str:
    """A field's value as text: strings as they are, the rest as JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def format_event(ev: Mapping[str, Any]) -> str:
    """One line for a person: local time, host, level, kind, msg, fields."""
    when = datetime.fromtimestamp(ev["t"]).isoformat(" ", "seconds")
    fields = " ".join(
        f"{k}={field_text(v)}"
        for k, v in sorted(ev.items())
        if k not in _RECORD_KEYS
    )
    text = ": ".join(s for s in (ev.get("msg", ""), fields) if s)
    return (
        f"{when} {ev['host']:10} {ev['level']:5} {ev['kind']:16} {text}"
    ).rstrip()

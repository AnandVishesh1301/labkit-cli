"""The NFS message bus (~/.lab): layout, server time, requests, events.

Single-writer rule: `nodes/<host>/` is written only by labd on <host>,
except `events.jsonl`, which every process on <host> appends to;
`requests/<host>/` files are created (never modified) by submitters and
consumed by labd on <host>; queue files follow the claim-owner rule.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from labkit.domain.events import event_record
from labkit.io.atomic_io import (
    atomic_write_json,
    atomic_write_text,
    create_only_json,
    nfs_retry,
    read_json,
    read_json_or_none,
)

HOLD_WANTS_FILE = "hold_wants.json"  # in a node's directory


@dataclass(frozen=True)
class Bus:
    """Paths and primitives of the bus rooted at `root`."""

    root: Path

    def node_dir(self, host: str) -> Path:
        """Directory written only by labd on `host`."""
        return self.root / "nodes" / host

    def requests_dir(self, host: str) -> Path:
        """Inbox of requests for labd on `host`."""
        return self.root / "requests" / host

    def queue_dir(self, run_set_id: str) -> Path:
        """Job queue of one run-set."""
        return self.root / "queue" / run_set_id

    def archive_dir(self, run_set_id: str) -> Path:
        """Queue of one run-set after `lab archive` moved it."""
        return self.root / "archive" / run_set_id

    def pause_file(self, run_set_id: str) -> Path:
        """Pause sentinel of a run-set ('ALL' pauses every run-set)."""
        return self.root / "pause" / run_set_id

    def pause(self, run_set_id: str, note: str) -> None:
        """Create the pause sentinel of a run-set, with `note` as its text."""
        atomic_write_text(self.pause_file(run_set_id), note + "\n")

    def last_heartbeat(self, host: str) -> float | None:
        """Server time of the last heartbeat of labd on `host`, if any."""
        beat = read_json_or_none(self.node_dir(host) / "heartbeat.json")
        return None if beat is None else beat["server_t"]

    @nfs_retry()
    def server_now(self) -> float:
        """Current NFS server time, read from a probe file's mtime."""
        probe = self.root / "clock" / f"probe.{os.uname().nodename}"
        probe.parent.mkdir(parents=True, exist_ok=True)
        with probe.open("w") as fh:
            fh.write(str(time.time()))
        return probe.stat().st_mtime

    def submit_request(self, host: str, kind: str, body: dict[str, Any]) -> str:
        """Create a request file for labd on `host`; return its id."""
        rid = f"{time.time():.6f}_{uuid.uuid4().hex[:8]}"
        create_only_json(
            self.requests_dir(host) / f"{rid}.json",
            {"id": rid, "kind": kind, "body": body},
        )
        return rid

    def pending_requests(
        self, host: str
    ) -> Iterator[tuple[Path, dict[str, Any]]]:
        """Unconsumed requests for `host`, oldest first."""
        d = self.requests_dir(host)
        if not d.is_dir():
            return
        done = self.node_dir(host) / "consumed"
        for p in sorted(d.glob("*.json")):
            if (done / p.name).exists():
                continue
            yield p, read_json(p)

    def mark_consumed(
        self, host: str, req_path: Path, outcome: dict[str, Any]
    ) -> None:
        """Record that labd on `host` processed a request."""
        atomic_write_json(
            self.node_dir(host) / "consumed" / req_path.name, outcome
        )

    def request_outcome(self, host: str, rid: str) -> dict[str, Any] | None:
        """Outcome of a processed request, or None if still pending."""
        return read_json_or_none(
            self.node_dir(host) / "consumed" / f"{rid}.json"
        )

    def events_file(self, host: str) -> Path:
        """Event log of `host`, appended only by processes on `host`."""
        return self.node_dir(host) / "events.jsonl"

    def append_event(
        self,
        host: str,
        kind: str,
        level: str = "INFO",
        msg: str = "",
        **fields: Any,
    ) -> None:
        """Append one event to this host's log, stamped with server time.

        An append that fails is logged and dropped, so recording an event
        never stops its caller.
        """
        path = self.events_file(host)
        try:
            rec = event_record(
                self.server_now(), host, kind, level, msg, **fields
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        except OSError:
            logger.exception("event {} not recorded", kind)

    @nfs_retry()
    def read_events(
        self, host: str, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        """Read the events of `host` from byte `offset` on.

        Returns:
            The records of the complete lines and the offset after the last
            one; a line still being written is left for the next read.
        """
        try:
            with self.events_file(host).open("rb") as fh:
                fh.seek(offset)
                data = fh.read()
        except FileNotFoundError:
            return [], offset
        end = data.rfind(b"\n") + 1
        return [json.loads(ln) for ln in data[:end].splitlines()], offset + end

    def event_hosts(self) -> list[str]:
        """Hosts that have an event log, sorted."""
        logs = (self.root / "nodes").glob("*/events.jsonl")
        return sorted(p.parent.name for p in logs)

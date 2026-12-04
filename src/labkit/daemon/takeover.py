"""`lab takeover`: requeue the jobs a silent node has claimed."""

from __future__ import annotations

from labkit.daemon.runner import finalize_lost
from labkit.domain.events import EventKind
from labkit.domain.jobs import EXIT_LOST, RetryDecision, retry_decision
from labkit.domain.schedule import NODE_SILENT_S
from labkit.io.bus_io import Bus
from labkit.io.queue_io import unfinished_claims


class NodeAliveError(RuntimeError):
    """Raised when the node to take over from still sends heartbeats."""


def takeover(
    bus: Bus,
    node: str,
    reason: str,
    this_host: str,
    run_set_id: str | None = None,
    dry_run: bool = False,
) -> list[tuple[str, str, RetryDecision]]:
    """Give up the unfinished claims of a node that has gone silent.

    Each claimed job loses the attempt that ran on `node`, as when its
    runner dies: it is pending again if attempts remain and failed
    otherwise, and its cap slots are free. A runner of `node` that is in
    fact alive finds its claim gone, writes nothing and is killed by its
    labd, so the job never ends twice; until then it may run twice.

    Args:
        bus: The bus.
        node: The silent node.
        reason: Why, for the event log.
        this_host: Host whose event log records the takeover.
        run_set_id: Only the claims in this run-set.
        dry_run: Change nothing.

    Returns:
        `(run_set_id, jobkey, decision)` per job taken over.

    Raises:
        NodeAliveError: The last heartbeat of `node` is younger than
            NODE_SILENT_S.
    """
    now = bus.server_now()
    age_s = now - (bus.last_heartbeat(node) or 0.0)
    if age_s < NODE_SILENT_S:
        raise NodeAliveError(
            f"{node} sent a heartbeat {age_s:.0f} s ago; a takeover needs "
            f"{NODE_SILENT_S:.0f} s of silence"
        )
    taken = []
    for store, key, own in unfinished_claims(bus.root, node, run_set_id):
        job = store.job(key)
        if dry_run:
            att = store.attempts(key)
            decision = retry_decision(
                EXIT_LOST,
                att["attempt"] + 1,
                job.max_attempts,
                att["tempfails"],
            )
        else:
            decision = finalize_lost(
                store, bus, key, own, now, logged_on=this_host
            )
            bus.append_event(
                this_host,
                EventKind.JOB_TAKEN_OVER,
                run_set=job.run_set_id,
                job=key,
                from_node=node,
                reason=reason,
            )
        taken.append((job.run_set_id, key, decision))
    return taken

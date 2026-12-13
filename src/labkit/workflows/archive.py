"""`lab archive`: move an ended run-set's queue out of labd's pass."""

from __future__ import annotations

from labkit.domain.meta import archive_refusal
from labkit.io.bus_io import Bus
from labkit.io.queue_io import QueueStore, move_queue, waiting_for


class ArchiveError(RuntimeError):
    """Raised when a run-set cannot be archived."""


def archive_run_set(bus: Bus, run_set_id: str) -> dict[str, int]:
    """Move an ended run-set from `queue/` to `archive/`.

    The move is one rename. The queue is checked again after it: a run-set
    that a requeue or submit reopened meanwhile is moved back.

    Args:
        bus: The bus.
        run_set_id: The run-set.

    Returns:
        Its outcome counts, from its end marker.

    Raises:
        ArchiveError: It is already archived, has no queue, has not ended,
            has pending or running jobs or live claims, or a queued run-set
            waits for it.
    """
    src, dst = bus.queue_dir(run_set_id), bus.archive_dir(run_set_id)
    if dst.exists():
        raise ArchiveError(f"{run_set_id} is already archived")
    store = QueueStore(src)
    if not store.jobkeys():
        raise ArchiveError(f"{run_set_id} has no queue")
    why = archive_refusal(
        run_set_id,
        store.is_done(),
        store.has_open_jobs(),
        store.live_claims(),
        waiting_for(bus.root, run_set_id),
    )
    if why:
        raise ArchiveError(why)
    move_queue(src, dst)
    moved = QueueStore(dst)
    why = archive_refusal(
        run_set_id,
        moved.is_done(),
        moved.has_open_jobs(),
        moved.live_claims(),
        (),
    )
    if why:
        move_queue(dst, src)
        raise ArchiveError(f"{why}; it changed while archiving, left queued")
    done = moved.done()
    if done is None:
        move_queue(dst, src)
        raise ArchiveError(f"{run_set_id} lost its DONE marker; left queued")
    return dict(done["counts"])

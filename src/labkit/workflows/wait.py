"""`lab wait`: block until a run-set has ended."""

from __future__ import annotations

import time

from labkit.domain.jobs import outcome_counts
from labkit.io.queue_io import QueueStore

EXIT_FAILED = 1
EXIT_NO_QUEUE = 2
EXIT_TIMEOUT = 124


def wait_run_set(
    store: QueueStore, timeout_s: float | None, interval_s: float
) -> tuple[int, dict[str, int]]:
    """Poll a run-set's queue until none of its jobs is pending or running.

    A paused run-set with pending jobs has not ended, so this keeps waiting
    for it.

    Args:
        store: The run-set's queue.
        timeout_s: Give up after this long (None = never).
        interval_s: Seconds between polls.

    Returns:
        The exit code and the last count of jobs per state: 0 if every job
        ended with exit code 0, EXIT_FAILED if a job failed or is blocked,
        EXIT_TIMEOUT on timeout, EXIT_NO_QUEUE if the queue has no jobs.
    """
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    while True:
        summary = store.summary()
        if not sum(summary.values()):
            return EXIT_NO_QUEUE, summary
        counts = outcome_counts(summary)
        if counts is not None:
            bad = counts["failed"] or counts["blocked"]
            return (EXIT_FAILED if bad else 0), summary
        left = interval_s if deadline is None else deadline - time.monotonic()
        if left <= 0:
            return EXIT_TIMEOUT, summary
        time.sleep(min(interval_s, left))

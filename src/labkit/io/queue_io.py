"""File-based job queue for one run-set.

Layout under `<bus>/queue/<run_set_id>/`:
    jobs/<jobkey>.json        create-only job spec
    claims/<jobkey>/          atomic mkdir = claim
    claims/<jobkey>/owner.json  node, runner pid/starttime, boot_id, gpus
    results/<jobkey>.json     final outcome (a result always wins)
    attempts/<jobkey>.json    attempt counters (written only by the claim owner)
    logs/<jobkey>.<n>.<host>.log  one log per attempt
    meta.json                 create-only scheduling settings (first submit)
    override.json             settings changed later (`lab priority`, `limit`)
    slots/<scope>/<n>/<jobkey>  atomic mkdir = one of a cap's running slots
    DONE                      create-only end marker: outcome counts and time

`lab archive` renames an ended run-set's whole directory to
`<bus>/archive/<run_set_id>/` (same layout), out of labd's pass.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from labkit.domain.jobs import (
    EXIT_CANCELLED,
    OUTCOMES,
    Job,
    JobState,
    job_state,
)
from labkit.domain.meta import After, ChainGate, RunSetMeta, chain_gate
from labkit.domain.schedule import withdraw_targets
from labkit.io.atomic_io import (
    atomic_write_json,
    create_only_json,
    nfs_retry,
    read_json,
    read_json_or_none,
)

QUEUE = "queue"
ARCHIVE = "archive"


@dataclass(frozen=True)
class QueueStore:
    """Queue of one run-set."""

    root: Path

    def _job(self, key: str) -> Path:
        return self.root / "jobs" / f"{key}.json"

    def claim_dir(self, key: str) -> Path:
        """Claim directory of a job."""
        return self.root / "claims" / key

    def _result(self, key: str) -> Path:
        return self.root / "results" / f"{key}.json"

    def _attempts(self, key: str) -> Path:
        return self.root / "attempts" / f"{key}.json"

    def log_path(self, key: str, attempt: int, host: str) -> Path:
        """Log file of one attempt."""
        return self.root / "logs" / f"{key}.{attempt}.{host}.log"

    def add_job(self, job: Job) -> bool:
        """Create the job file; return False if an identical job exists.

        Raises:
            FileExistsError: A different job already uses this jobkey.
        """
        try:
            create_only_json(self._job(job.jobkey), job.to_json())
            return True
        except FileExistsError:
            if read_json(self._job(job.jobkey)) != json.loads(
                json.dumps(job.to_json())
            ):
                raise FileExistsError(
                    f"job {job.jobkey} exists with a different spec"
                ) from None
            return False

    def jobkeys(self) -> list[str]:
        """All jobkeys, sorted."""
        d = self.root / "jobs"
        return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []

    def job(self, key: str) -> Job:
        """Load one job."""
        return Job.from_json(read_json(self._job(key)))

    @nfs_retry()
    def try_claim(self, key: str) -> bool:
        """Atomically claim a job (mkdir); False if already claimed."""
        (self.root / "claims").mkdir(parents=True, exist_ok=True)
        try:
            self.claim_dir(key).mkdir()
        except FileExistsError:
            return False
        if self.result(key) is not None:  # finished between scan and claim
            self.claim_dir(key).rmdir()
            return False
        return True

    def write_owner(self, key: str, owner: dict[str, Any]) -> None:
        """Record the claim owner (node, runner pid, boot_id, gpus, ...)."""
        atomic_write_json(self.claim_dir(key) / "owner.json", owner)

    def owner(self, key: str) -> dict[str, Any] | None:
        """Claim owner record, or None (unclaimed or not yet written)."""
        return read_json_or_none(self.claim_dir(key) / "owner.json")

    def claimed_keys(self) -> list[str]:
        """Jobkeys that have a claim directory, sorted."""
        d = self.root / "claims"
        return sorted(os.listdir(d)) if d.is_dir() else []

    def live_claims(self) -> list[str]:
        """Claimed jobs that have no result yet."""
        return [k for k in self.claimed_keys() if self.result(k) is None]

    def is_claimed(self, key: str) -> bool:
        """Whether a claim directory exists."""
        return self.claim_dir(key).is_dir()

    @nfs_retry()
    def release_claim(self, key: str) -> None:
        """Remove a claim (only its owner, or labd for its own dead claims)."""
        shutil.rmtree(self.claim_dir(key), ignore_errors=False)

    def write_result(self, key: str, result: dict[str, Any]) -> None:
        """Write the final result (create-only: a result is never replaced)."""
        create_only_json(self._result(key), result)

    def result(self, key: str) -> dict[str, Any] | None:
        """Final result, or None."""
        return read_json_or_none(self._result(key))

    def attempts(self, key: str) -> dict[str, Any]:
        """Attempt counters: attempt, tempfails, not_before.

        After an attempt that was retried or requeued, `last` holds its
        `rc`, `node` and `gpus`.
        """
        return read_json_or_none(self._attempts(key)) or {
            "attempt": 0,
            "tempfails": 0,
            "not_before": 0.0,
        }

    def write_attempts(self, key: str, rec: dict[str, Any]) -> None:
        """Update attempt counters (claim owner only)."""
        atomic_write_json(self._attempts(key), rec)

    def withdraw(self, jobkey: str, now: float) -> list[str]:
        """Cancel the jobs that have not started.

        Each is claimed with the same mkdir a node takes to start it, so of
        a cancel and a node that try at once exactly one gets the job. The
        cancel then writes the job's result and keeps the claim, as a
        runner does for a finished job.

        Args:
            jobkey: Only this job ('' = every job of the run-set).
            now: NFS server time.

        Returns:
            The jobs cancelled; a job a node claimed first is not one.
        """
        chain = self.chain(self.meta().after)
        states = {k: self.state(k, chain=chain) for k in self.jobkeys()}
        withdrawn = []
        for key in withdraw_targets(states, jobkey):
            if not self.try_claim(key):
                continue
            attempt = self.attempts(key)["attempt"]
            self.write_result(
                key,
                {
                    "key": key,
                    "rc": EXIT_CANCELLED,
                    "attempt": attempt,
                    "end": now,
                },
            )
            self.write_owner(key, {"t": now, "finished_at": now})
            withdrawn.append(key)
        return withdrawn

    @nfs_retry()
    def requeue(self, key: str) -> None:
        """Operator requeue of a finished job: drop result, counters, claim."""
        self._result(key).unlink(missing_ok=True)
        self._attempts(key).unlink(missing_ok=True)
        shutil.rmtree(self.claim_dir(key), ignore_errors=True)

    def record_meta(self, meta: RunSetMeta) -> RunSetMeta:
        """Record the settings of a first submit; return what is on record.

        `meta.json` is create-only: a later submit leaves it as it is.
        """
        path = self.root / "meta.json"
        try:
            create_only_json(path, meta.to_json())
            return meta
        except FileExistsError:
            return RunSetMeta.from_json(read_json(path))

    def _override(self) -> dict[str, Any]:
        return read_json_or_none(self.root / "override.json") or {}

    def meta(self) -> RunSetMeta:
        """Scheduling settings in force: `meta.json` plus the overrides."""
        recorded = read_json_or_none(self.root / "meta.json") or {}
        return RunSetMeta.from_json(recorded).with_override(self._override())

    def set_priority(self, priority: int) -> None:
        """Override the run-set's priority."""
        atomic_write_json(
            self.root / "override.json",
            {**self._override(), "priority": priority},
        )

    def set_max_running(self, cap: int, stage: str = "") -> None:
        """Override the cap of the run-set, or of one stage (0 = no cap)."""
        override = self._override()
        if stage:
            stages = override.get("stage_max_running", {})
            override["stage_max_running"] = {**stages, stage: cap}
        else:
            override["max_running"] = cap
        atomic_write_json(self.root / "override.json", override)

    def chain(self, after: Sequence[After]) -> ChainGate:
        """Whether the run-sets this one waits for let its jobs start."""
        return chain_gate(
            after,
            {a.run_set: self._upstream(a.run_set).summary() for a in after},
        )

    def _upstream(self, run_set_id: str) -> QueueStore:
        """Queue of a run-set this one waits for.

        A queued run-set finds it next to itself. An archived one looks in
        the archive first, then in the queue (`lab archive` refuses to move
        a run-set that a queued one waits for).
        """
        sibling = self.root.parent / run_set_id
        if self.root.parent.name != ARCHIVE or sibling.is_dir():
            return QueueStore(sibling)
        return QueueStore(self.root.parent.parent / QUEUE / run_set_id)

    @nfs_retry()
    def _take_slot(self, slot: str, key: str) -> bool:
        d = self.root / "slots" / slot
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir()
        except FileExistsError:
            return False
        (d / key).touch()
        return True

    def take_slots(self, key: str, caps: Mapping[str, int]) -> list[str] | None:
        """Take one running slot per cap for a job this node has claimed.

        Slot `<n>` of a cap is the directory `slots/<scope>/<n>/`, created
        with mkdir, so of several nodes that try for the last one exactly
        one gets it. It holds an empty file named after its job.

        Args:
            key: The claimed job.
            caps: Most jobs running at once, per scope name.

        Returns:
            The slots as `<scope>/<n>`, or None, with nothing kept, when a
            cap has no free slot.
        """
        taken: list[str] = []
        for scope, cap in caps.items():
            slots = (f"{scope}/{n}" for n in range(cap))
            slot = next((s for s in slots if self._take_slot(s, key)), None)
            if slot is None:
                self.free_slots(key, taken)
                return None
            taken.append(slot)
        return taken

    @nfs_retry()
    def free_slots(self, key: str, slots: Iterable[str]) -> None:
        """Give back the slots a job holds; slots of other jobs are left."""
        for slot in slots:
            d = self.root / "slots" / slot
            try:
                (d / key).unlink()
            except FileNotFoundError:
                continue
            _rmdir_if_empty(d)

    def remove_stale_slots(self, now: float, grace_s: float) -> None:
        """Remove slots that no running job holds.

        A slot is stale when its job has no claim or already has a result,
        or when it names no job. Any node may remove a stale slot older
        than `grace_s`; the age keeps a node whose NFS client has not seen
        a new claim yet from freeing the slot of a job that just started.

        Args:
            now: NFS server time.
            grace_s: Minimum age of a slot that is removed.
        """
        for d in self.root.glob("slots/*/*"):
            try:
                if now - d.stat().st_mtime < grace_s:
                    continue
                keys = os.listdir(d)
            except FileNotFoundError:
                continue
            if not keys:
                _rmdir_if_empty(d)
            for key in keys:
                if not self.is_claimed(key) or self.result(key) is not None:
                    self.free_slots(key, [f"{d.parent.name}/{d.name}"])

    def state(
        self, key: str, job: Job | None = None, chain: ChainGate | None = None
    ) -> JobState:
        """Derived state of one job.

        Args:
            key: The job.
            job: Its job file, when the caller has loaded it.
            chain: `self.chain(...)`, when the caller has computed it.
        """
        j = job or self.job(key)
        if chain is None:
            chain = self.chain(self.meta().after)
        res = self.result(key)
        return job_state(
            self.is_claimed(key),
            res["rc"] if res else None,
            self.dep_rcs(j),
            chain.blocked,
        )

    def _rc(self, key: str) -> int | None:
        res = self.result(key)
        return None if res is None else int(res["rc"])

    def dep_rcs(self, job: Job) -> list[int | None]:
        """Result codes of a job's dependencies (None = unfinished)."""
        return [self._rc(d) for d in job.deps]

    def summary(self, keys: Iterable[str] | None = None) -> dict[str, int]:
        """Count of jobs per derived state.

        The count of a whole run-set that is marked as ended comes from
        its marker, without reading its job files.
        """
        out = {s.value: 0 for s in JobState}
        done = self.done() if keys is None else None
        if done is not None:
            return {**out, **done["counts"]}
        chain = self.chain(self.meta().after)
        for k in keys if keys is not None else self.jobkeys():
            out[self.state(k, chain=chain).value] += 1
        return out

    def _outcomes(self) -> dict[str, int] | None:
        """Jobs per outcome, read from the job files.

        Returns:
            None while a job is pending or running, or the queue is empty.
        """
        chain = self.chain(self.meta().after)
        counts = {s.value: 0 for s in OUTCOMES}
        for key in self.jobkeys():
            state = self.state(key, chain=chain)
            if state not in OUTCOMES:
                return None
            counts[state.value] += 1
        return counts if any(counts.values()) else None

    def has_open_jobs(self) -> bool:
        """Whether a job is pending or running, read from the job files."""
        return self._outcomes() is None

    def is_done(self) -> bool:
        """Whether the run-set is marked as ended."""
        return (self.root / "DONE").exists()

    def done(self) -> dict[str, Any] | None:
        """The end marker: outcome `counts` and time `t` (None = no marker)."""
        return read_json_or_none(self.root / "DONE")

    def mark_done(self, now: float) -> dict[str, int] | None:
        """Mark the run-set as ended once none of its jobs can still run.

        The marker is create-only, so of several nodes exactly one marks a
        run-set. The jobs are read again after the create: a job requeued
        or added in between leaves the run-set unmarked.

        Args:
            now: NFS server time.

        Returns:
            The outcome counts if this call marked the run-set, else None.
        """
        counts = self._outcomes()
        if counts is None:
            return None
        try:
            create_only_json(self.root / "DONE", {"counts": counts, "t": now})
        except FileExistsError:
            return None
        if self._outcomes() is None:
            self.unmark_done()
            return None
        return counts

    @nfs_retry()
    def unmark_done(self) -> None:
        """Remove the end marker, so labd reads the run-set's jobs again."""
        (self.root / "DONE").unlink(missing_ok=True)


def _rmdir_if_empty(d: Path) -> None:
    try:
        d.rmdir()
    except OSError as err:
        if err.errno not in (errno.ENOENT, errno.ENOTEMPTY):
            raise


def list_run_sets(bus_root: Path, archived: bool = False) -> list[str]:
    """Run-set ids that have a queue (or, with `archived`, an archived one)."""
    d = bus_root / (ARCHIVE if archived else QUEUE)
    return (
        sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []
    )


def waiting_for(bus_root: Path, run_set_id: str) -> list[str]:
    """Queued run-sets that name `run_set_id` in `after`."""
    return [
        rs
        for rs in list_run_sets(bus_root)
        if rs != run_set_id
        and any(
            a.run_set == run_set_id
            for a in QueueStore(bus_root / QUEUE / rs).meta().after
        )
    ]


def move_queue(src: Path, dst: Path) -> None:
    """Rename a run-set's queue directory to `dst` (atomic on one mount).

    Raises:
        OSError: `dst` exists and is not empty, or `src` is gone.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.rename(src, dst)


def open_queues(bus_root: Path) -> Iterator[tuple[str, QueueStore]]:
    """Run-set id and queue of every run-set not marked as ended."""
    for rs in list_run_sets(bus_root):
        store = QueueStore(bus_root / "queue" / rs)
        if not store.is_done():
            yield rs, store


def reopen(bus_root: Path, run_set_id: str) -> None:
    """Remove the end marker of a run-set and of those that wait for it.

    A run-set can have ended because one it waits for blocked its jobs;
    jobs requeued there give them a new chance.
    """
    queues = bus_root / "queue"
    waits_for = {
        rs: {a.run_set for a in QueueStore(queues / rs).meta().after}
        for rs in list_run_sets(bus_root)
    }
    seen: set[str] = set()
    todo = [run_set_id]
    while todo:
        rs = todo.pop()
        if rs not in seen:
            seen.add(rs)
            QueueStore(queues / rs).unmark_done()
            todo.extend(w for w, after in waits_for.items() if rs in after)


def unfinished_claims(
    bus_root: Path, node: str, run_set_id: str | None = None
) -> list[tuple[QueueStore, str, dict[str, Any]]]:
    """Claims of `node` whose jobs have no result yet.

    Args:
        bus_root: The bus.
        node: The claim owner.
        run_set_id: Only this run-set (None = every run-set not marked as
            ended).

    Returns:
        `(queue, jobkey, owner record)` per claim.
    """
    claims = []
    for rs, store in open_queues(bus_root):
        if run_set_id not in (None, rs):
            continue
        for key in store.claimed_keys():
            own = store.owner(key)
            if (
                own
                and own.get("node") == node
                and "finished_at" not in own
                and store.result(key) is None
            ):
                claims.append((store, key, own))
    return claims


def orphan_claim_age(store: QueueStore, key: str, now: float) -> float | None:
    """Age (server time) of a claim dir that has no owner.json, else None."""
    cd = store.claim_dir(key)
    if not cd.is_dir() or (cd / "owner.json").exists():
        return None
    return now - os.stat(cd).st_mtime

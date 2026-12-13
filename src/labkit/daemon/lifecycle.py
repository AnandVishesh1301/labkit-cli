"""Runners of one node's jobs: adoption, reaping, cancellation, yields."""

from __future__ import annotations

import shutil
import signal
import time
from collections.abc import Mapping, Sequence
from typing import Any

from labkit.daemon.node import Node
from labkit.daemon.runner import finalize_lost
from labkit.domain.events import EventKind
from labkit.domain.jobs import (
    CANCEL_GRACE_S,
    EXIT_CANCELLED,
    EXIT_LOST,
    EXIT_RETRY,
    EXIT_YIELDED,
    Job,
)
from labkit.domain.leases import Lease
from labkit.domain.schedule import (
    YieldTarget,
    breaker_trips,
    cancel_targets,
    next_fail_streak,
)
from labkit.io.atomic_io import read_json_or_none
from labkit.io.proc_io import (
    is_alive,
    kill_tree,
    module_args,
    signal_group,
    signal_process,
    starttime,
)
from labkit.io.queue_io import QueueStore, open_queues, orphan_claim_age

RUNNER_MODULE = "labkit.daemon.runner"
ORPHAN_CLAIM_GRACE_S = 300.0
CONTENDED_S = 600.0


def runner_args(run_set_id: str, jobkey: str) -> list[str]:
    """Leading arguments of a runner: the job it runs."""
    return ["--run-set", run_set_id, "--jobkey", jobkey]


class Lifecycle:
    """Runners this labd started or adopted, until their jobs are final.

    Attributes:
        runners: `(run_set_id, jobkey, cpus)` per runner PID.
        cancels: `[first cancel time, start, boot_id]` per cancelled runner
            PID; kept in `cancels.json` so it survives a labd re-exec.
        yields: `[yield time, start, boot_id]` per runner asked to yield;
            kept in `yields.json`.
        fail_streak: Consecutive failed runners per run-set.
        contended: Local time until which a GPU counts as busy because a
            job found it contended.
        unclaimed: Start time per runner PID that was alive on the last
            pass although its claim was finished or not its own.
    """

    def __init__(self, node: Node) -> None:
        self.node = node
        self.runners: dict[int, tuple[str, str, int]] = {}
        self.fail_streak: dict[str, int] = {}
        self.contended: dict[int, float] = {}
        self.unclaimed: dict[int, int | None] = {}
        self.cancels = _load_signalled(node, "cancels.json")
        self.yields = _load_signalled(node, "yields.json")

    def adopt(self) -> None:
        """Track this node's live runners that an earlier labd started.

        Those are the runners the claims name and the ones the earlier
        labd published as running, which may have lost their claim since.
        """
        for rs, store in open_queues(self.node.paths.bus):
            for key in store.jobkeys():
                own = store.owner(key)
                if (
                    own
                    and own.get("node") == self.node.host
                    and "finished_at" not in own
                    and is_alive(
                        own.get("pid"), own.get("start"), own.get("boot_id")
                    )
                ):
                    cpus = store.job(key).requirements.cpus
                    self.runners[own["pid"]] = (rs, key, cpus)
        published = read_json_or_none(self.node.ndir / "jobs_running.json")
        for j in (published or {}).get("jobs", []):
            argv = runner_args(j["run_set"], j["job"])
            running = module_args(j["pid"], RUNNER_MODULE) or []
            if running[: len(argv)] == argv:
                self.runners.setdefault(
                    j["pid"], (j["run_set"], j["job"], j["cpus"])
                )

    def track(self, pid: int, job: Job) -> None:
        """Track the runner `pid` that was just started for `job`."""
        self.runners[pid] = (job.run_set_id, job.jobkey, job.requirements.cpus)

    def cpu_used(self) -> int:
        """CPU threads of the tracked runners' jobs."""
        return sum(c for _rs, _k, c in self.runners.values())

    def contended_gpus(self, now: float) -> set[int]:
        """GPUs still marked contended at local time `now`; drops the rest."""
        self.contended = {g: t for g, t in self.contended.items() if t > now}
        return set(self.contended)

    def reap(self, now: float) -> None:
        """Finalize this node's dead runners; kill those that lost a claim."""
        host = self.node.host
        for pid, (rs, key, _c) in list(self.runners.items()):
            store = QueueStore(self.node.bus.queue_dir(rs))
            own = store.owner(key)
            if (
                own is None
                or (own.get("node"), own.get("pid")) != (host, pid)
                or "finished_at" in own
            ):
                self._ended_claim(pid, rs, key)
                continue
            if not is_alive(pid, own.get("start"), own.get("boot_id")):
                self._finalize_dead(store, key, own, now)
                self._runner_finished(rs, key)
                del self.runners[pid]
        for _rs, store in open_queues(self.node.paths.bus):
            store.remove_stale_slots(now, ORPHAN_CLAIM_GRACE_S)
            for key in store.jobkeys():
                own = store.owner(key)
                if (
                    own
                    and own.get("node") == host
                    and "finished_at" not in own
                    and own.get("pid") not in self.runners
                ):
                    if not is_alive(
                        own.get("pid"), own.get("start"), own.get("boot_id")
                    ):
                        self._finalize_dead(store, key, own, now)
                age = orphan_claim_age(store, key, now)
                if age is not None and age > ORPHAN_CLAIM_GRACE_S:
                    shutil.rmtree(store.claim_dir(key), ignore_errors=True)

    def _ended_claim(self, pid: int, rs: str, key: str) -> None:
        """Stop tracking a runner whose claim is finished or not its own.

        A runner that finished or released its claim exits at once and
        gets one pass to do so. One that is still alive on the next pass
        lost its claim to `lab takeover` or `lab requeue` and is killed.
        """
        boot = self.node.boot
        if pid not in self.unclaimed:
            start = starttime(pid)
            if is_alive(pid, start, boot):
                self.unclaimed[pid] = start
                return
        elif is_alive(pid, self.unclaimed.pop(pid), boot):
            self.node.emit(
                EventKind.RUNNER_SUPERSEDED,
                "WARN",
                "runner lost its claim; killed",
                run_set=rs,
                job=key,
                runner=pid,
                killed=kill_tree(pid),
            )
            del self.runners[pid]
            return
        self._runner_finished(rs, key)
        del self.runners[pid]

    def _finalize_dead(
        self, store: QueueStore, key: str, own: dict[str, Any], now: float
    ) -> None:
        pid = own.get("pid")
        if pid in self.cancels:
            rc = EXIT_CANCELLED
        elif pid in self.yields:
            rc = EXIT_YIELDED
        else:
            rc = EXIT_LOST
        finalize_lost(store, self.node.bus, key, own, now, rc)

    def _runner_finished(self, rs: str, key: str) -> None:
        bus, host = self.node.bus, self.node.host
        store = QueueStore(bus.queue_dir(rs))
        res = store.result(key)
        last = store.attempts(key).get("last", {})
        ended = res or (last if last.get("node") == host else {})
        rc = ended.get("rc")
        if rc == EXIT_RETRY:
            for g in ended.get("gpus", []):
                self.contended[g] = time.time() + CONTENDED_S
            if res is None:
                return
        streak = next_fail_streak(self.fail_streak.get(rs, 0), rc)
        self.fail_streak[rs] = streak
        if breaker_trips(streak) and not bus.pause_file(rs).exists():
            bus.pause(rs, f"circuit breaker on {host} at {time.time()}")
            self.node.emit(
                EventKind.BREAKER_PAUSED,
                "ALERT",
                "run-set paused by circuit breaker",
                run_set=rs,
                streak=streak,
            )
            self.node.emit(
                EventKind.RUN_SET_PAUSED,
                run_set=rs,
                reason=f"circuit breaker on {host}",
            )

    def cancel(
        self,
        body: dict[str, Any],
        leases: Mapping[int, Lease],
        now: float,
        packed: Mapping[int, Sequence[Lease]] | None = None,
    ) -> dict[str, Any]:
        """Serve a cancel request: SIGTERM the matching runners.

        Args:
            body: The request body (`run_set_id`, optional `jobkey`).
            leases: This node's leases; their JOB entries reach runners
                started before a labd re-exec that adoption missed.
            now: NFS server time.
            packed: This node's packed JOB leases, used as `leases`.
        """
        run_set = body.get("run_set_id", "")
        targets = cancel_targets(
            self.runners, leases, run_set, body.get("jobkey") or "", packed
        )
        killed = []
        for pid, key in targets:
            if signal_group(pid, signal.SIGTERM):
                killed.append(key)
                self.cancels.setdefault(
                    pid, [now, starttime(pid), self.node.boot]
                )
                self.node.emit(
                    EventKind.JOB_CANCELLED, run_set=run_set, job=key
                )
        self._save_cancels()
        return {"ok": True, "cancelled": killed}

    def escalate_cancels(self, now: float) -> None:
        """Kill cancelled jobs still running after CANCEL_GRACE_S (own only)."""
        changed = False
        for pid, (t, start, boot) in list(self.cancels.items()):
            if not is_alive(pid, start, boot):
                del self.cancels[pid]
                changed = True
            elif now - t >= CANCEL_GRACE_S:
                killed = kill_tree(pid)
                self.node.emit(
                    EventKind.CANCEL_KILLED,
                    "WARN",
                    "cancelled job ignored SIGTERM; killed",
                    dedupe_s=600,
                    runner=pid,
                    killed=killed,
                )
        if changed:
            self._save_cancels()

    def _save_cancels(self) -> None:
        self.node.save(
            "cancels.json", {str(k): v for k, v in self.cancels.items()}
        )

    def yield_jobs(
        self, targets: Sequence[YieldTarget], cause: str, now: float
    ) -> list[str]:
        """Ask runners to yield (SIGUSR1) and record `job_yielded`.

        A runner is asked once, and only while the job's claim names it
        (node, PID, start time and boot id) and says it can yield; a
        cancelled runner is not asked.

        Args:
            targets: The runners.
            cause: `others` (other users joined its borrowed GPUs) or
                `pause` (`lab pause --now`).
            now: NFS server time.

        Returns:
            The jobkeys of the runners asked now.
        """
        asked = []
        for t in targets:
            if t.pid in self.yields or t.pid in self.cancels:
                continue
            store = QueueStore(self.node.bus.queue_dir(t.run_set_id))
            own = store.owner(t.jobkey) or {}
            if (
                (own.get("node"), own.get("pid")) != (self.node.host, t.pid)
                or not own.get("can_yield")
                or not is_alive(t.pid, own.get("start"), own.get("boot_id"))
                or not signal_process(t.pid, signal.SIGUSR1)
            ):
                continue
            self.yields[t.pid] = [now, starttime(t.pid), self.node.boot]
            self.node.emit(
                EventKind.JOB_YIELDED,
                run_set=t.run_set_id,
                job=t.jobkey,
                gpus=list(t.gpus),
                attempt=store.attempts(t.jobkey)["attempt"] + 1,
                ran_s=round(now - own.get("t", now)),
                cause=cause,
                taken=list(t.taken),
                others=t.others,
            )
            asked.append(t.jobkey)
        if asked:
            self._save_yields()
        return asked

    def forget_yields(self) -> None:
        """Forget the runners asked to yield that `reap` has seen end."""
        alive = {
            pid: v
            for pid, v in self.yields.items()
            if pid in self.runners or is_alive(pid, *v[1:])
        }
        if alive != self.yields:
            self.yields = alive
            self._save_yields()

    def _save_yields(self) -> None:
        self.node.save(
            "yields.json", {str(k): v for k, v in self.yields.items()}
        )


def _load_signalled(node: Node, name: str) -> dict[int, list[Any]]:
    """Runners recorded in `name` of the node dir, by PID."""
    raw = read_json_or_none(node.ndir / name) or {}
    return {int(k): v for k, v in raw.items()}

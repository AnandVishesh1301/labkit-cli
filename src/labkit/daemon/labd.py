"""labd: the per-node, per-user executor (one instance per node).

Every pass: sample GPUs twice -> reconcile leases (holds, jobs) -> consume
requests (hold/release/cancel) -> reap dead claims of this node -> mark the
run-sets that have ended -> schedule eligible jobs (pull from the queues of
the others) -> serve pending holds -> report silent nodes -> publish node
state to the bus. labd is the only writer of `<bus>/nodes/<host>/` and of
this node's leases. Runners and holders are detached and survive labd
restarts.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from labkit.daemon.holds import Holds
from labkit.daemon.lifecycle import RUNNER_MODULE, Lifecycle, runner_args
from labkit.daemon.node import Node
from labkit.domain.events import EventKind
from labkit.domain.fleet import Fleet, GpuSample, GpuState, classify_gpu
from labkit.domain.jobs import Job, JobState, deps_satisfied
from labkit.domain.leases import Lease, LeaseState
from labkit.domain.meta import RUN_SET_SCOPE, RunSetMeta, stage_scope
from labkit.domain.schedule import (
    NODE_SILENT_S,
    Reservation,
    RunSetRank,
    cpu_job_fits,
    mask_contended,
    node_eligible,
    place_job,
    request_expired,
    reserve_window,
    schedule_order,
)
from labkit.io.atomic_io import read_json_or_none
from labkit.io.bus_io import Bus
from labkit.io.env_io import (
    LabPaths,
    boot_id,
    current_user,
    hostname,
    labkit_root,
    load_fleet,
)
from labkit.io.proc_io import other_pids_running, spawn_detached, starttime
from labkit.io.queue_io import QueueStore, open_queues, unfinished_claims
from labkit.io.smi_io import SmiError, sample_gpus

PASS_INTERVAL_S = 30.0


@dataclass
class _RunSet:
    """One run-set as a scheduling pass sees it.

    Attributes:
        gpus_in_use: GPUs of its running jobs, on all nodes.
        running: Its running jobs per cap scope, on all nodes.
    """

    store: QueueStore
    meta: RunSetMeta
    gpus_in_use: int = 0
    running: Counter[str] = field(default_factory=Counter)

    def count_running(self, job: Job) -> None:
        """Count a job that runs, here or on another node."""
        self.gpus_in_use += job.requirements.gpus
        self.running[RUN_SET_SCOPE] += 1
        self.running[stage_scope(job.stage)] += 1

    def rank(self) -> RunSetRank:
        """Its rank among the run-sets with waiting jobs, as of now."""
        return RunSetRank(
            self.meta.priority, self.gpus_in_use, self.meta.submitted_at
        )


class Labd:
    """One labd instance: its node, leases, runners and the pass over them.

    Attributes:
        holds: The node's GPU leases.
        jobs: The node's job runners.
        waiting_since: When each waiting multi-GPU job, as
            `(run_set_id, jobkey)`, was first seen.
    """

    def __init__(self, fleet: Fleet, host: str, paths: LabPaths) -> None:
        bus = Bus(paths.bus)
        ndir = bus.node_dir(host)
        self.last_emit: dict[str, float] = {}
        self.node = Node(
            fleet=fleet,
            policy=fleet.node(host),
            host=host,
            paths=paths,
            bus=bus,
            ndir=ndir,
            boot=boot_id(),
            emit=self.emit,
        )
        self.holds = Holds(self.node, _load_leases(ndir))
        self.jobs = Lifecycle(self.node)
        self.waiting_since: dict[tuple[str, str], float] = {}
        self.jobs.adopt()

    def _save_leases(self) -> None:
        self.node.save(
            "leases.json",
            {
                "host": self.node.host,
                "t": time.time(),
                "leases": {
                    str(g): asdict(lz)
                    for g, lz in sorted(self.holds.leases.items())
                },
            },
        )

    def emit(
        self,
        kind: EventKind,
        level: str = "INFO",
        msg: str = "",
        dedupe_s: float = 0.0,
        dedupe_key: str | None = None,
        **kw: Any,
    ) -> None:
        """Append an event, at most once per `dedupe_s` for its kind and key.

        The key is `dedupe_key`, or else the event's fields.
        """
        k = f"{kind}|{sorted(kw.items()) if dedupe_key is None else dedupe_key}"
        now = time.time()
        if dedupe_s and now - self.last_emit.get(k, 0.0) < dedupe_s:
            return
        self.last_emit[k] = now
        self.node.bus.append_event(self.node.host, kind, level, msg, **kw)
        logger.info("{} {} {}", level, msg or kind, kw)

    def gpu_states(self) -> tuple[dict[int, GpuState], list[GpuSample]]:
        """Classify every GPU from two samples `sample_gap_s` apart."""
        d, user = self.node.fleet.defaults, current_user()
        s1 = sample_gpus()
        time.sleep(d.sample_gap_s)
        s2 = sample_gpus()
        by = {s.index: [s] for s in s1}
        for s in s2:
            by.setdefault(s.index, []).append(s)
        states = {g: classify_gpu(ss, user, d) for g, ss in by.items()}
        contended = self.jobs.contended_gpus(time.time())
        return mask_contended(states, contended), s2

    def handle_requests(
        self,
        states: dict[int, GpuState],
        samples: dict[int, GpuSample],
        now: float,
        gpus_known: bool,
    ) -> None:
        """Process hold / release / cancel requests addressed to this node.

        Hold requests stay pending while the GPUs could not be sampled; one
        whose `lab hold` stopped waiting is refused.
        """
        host, bus = self.node.host, self.node.bus
        for path, req in bus.pending_requests(host):
            kind, body = req["kind"], req["body"]
            expired = kind == "hold" and request_expired(body, now)
            if kind == "hold" and not gpus_known and not expired:
                continue
            try:
                if expired:
                    out = {"ok": False, "error": "expired before labd read it"}
                elif kind == "hold":
                    out = self.holds.hold(body, states, samples, now)
                elif kind == "release":
                    out = self.holds.release(body)
                elif kind == "cancel":
                    out = self.jobs.cancel(body, self.holds.leases, now)
                else:
                    out = {"ok": False, "error": f"unknown request {kind}"}
            except Exception as err:  # report, never crash the daemon
                logger.exception("request {} failed", path.name)
                out = {"ok": False, "error": repr(err)}
            bus.mark_consumed(host, path, {"t": now, **out})

    def _disk_ok(self) -> bool:
        policy = self.node.policy
        root = Path(policy.local) if policy.local else Path.home()
        free_gb = shutil.disk_usage(root).free / 1024**3
        if free_gb < policy.min_free_disk_gb:
            self.emit(
                EventKind.LOW_DISK,
                "WARN",
                "low disk; not admitting jobs",
                dedupe_s=3600,
                path=str(root),
                free_gb=round(free_gb),
            )
            return False
        return True

    def schedule(
        self,
        states: dict[int, GpuState],
        samples: dict[int, GpuSample],
        now: float,
    ) -> Reservation | None:
        """Claim and start eligible jobs; their GPUs become MINE in `states`.

        Jobs start in `schedule_order`, re-ranked after every start, and
        only while their run-set and stage are below `max_running`.

        Returns:
            The GPU window kept for a waiting multi-GPU job, if any.
        """
        bus, policy = self.node.bus, self.node.policy
        if bus.pause_file("ALL").exists() or not self._disk_ok():
            return None
        run_sets: dict[str, _RunSet] = {}
        candidates: list[Job] = []
        for rs, store in open_queues(self.node.paths.bus):
            if bus.pause_file(rs).exists():
                continue
            run_set = run_sets[rs] = _RunSet(store, store.meta())
            chain = store.chain(run_set.meta.after)
            for key in store.jobkeys():
                job = store.job(key)
                state = store.state(key, job, chain)
                if state is JobState.RUNNING:
                    run_set.count_running(job)
                if state is not JobState.PENDING or chain.reason:
                    continue
                if not node_eligible(job, policy):
                    continue
                if not deps_satisfied(store.dep_rcs(job)):
                    continue
                if store.attempts(key)["not_before"] > now:
                    continue
                candidates.append(job)

        def ordered() -> list[Job]:
            ranks = {rs: run_set.rank() for rs, run_set in run_sets.items()}
            return schedule_order(candidates, ranks)

        candidates = ordered()
        leases = self.holds.leases
        reserved, first_seen = reserve_window(
            candidates,
            policy,
            states,
            leases,
            self.waiting_since,
            now,
        )
        self.waiting_since.update(first_seen)
        while candidates:
            job = candidates.pop(0)
            run_set = run_sets[job.run_set_id]
            r = job.requirements
            caps = run_set.meta.caps(job.stage)
            if any(run_set.running[s] >= cap for s, cap in caps.items()):
                continue
            if r.gpus == 0:
                if not cpu_job_fits(r.cpus, self.jobs.cpu_used(), policy):
                    continue
                started = self._start(run_set.store, job, [], now, caps)
            else:
                alloc = place_job(
                    job,
                    policy,
                    states,
                    leases,
                    samples,
                    reserved,
                    self.node.fleet.defaults.hold_share_reserve_gb,
                )
                if not alloc.ok:
                    continue
                started = self._start(
                    run_set.store,
                    job,
                    list(alloc.gpus),
                    now,
                    caps,
                    alloc.from_holds,
                    alloc.shared,
                )
                if started:
                    for g in alloc.gpus:
                        states[g] = GpuState.MINE
            if started:
                run_set.count_running(job)
                candidates = ordered()
        return reserved

    def _start(
        self,
        store: QueueStore,
        job: Job,
        gpus: list[int],
        now: float,
        caps: Mapping[str, int],
        from_holds: tuple[int, ...] = (),
        shared: tuple[int, ...] = (),
    ) -> bool:
        attempt = store.attempts(job.jobkey)["attempt"] + 1
        if not store.try_claim(job.jobkey):
            return False
        slots = store.take_slots(job.jobkey, caps)
        if slots is None:
            store.release_claim(job.jobkey)
            return False
        if from_holds and not self.holds.handoff(from_holds, job):
            self.emit(
                EventKind.HANDOFF_TIMEOUT,
                "WARN",
                "handoff timeout; job requeued",
                run_set=job.run_set_id,
                job=job.jobkey,
                gpus=list(from_holds),
            )
            store.free_slots(job.jobkey, slots)
            store.release_claim(job.jobkey)
            return False
        pid = spawn_detached(
            [
                sys.executable,
                "-m",
                RUNNER_MODULE,
                *runner_args(job.run_set_id, job.jobkey),
                "--gpus",
                ",".join(map(str, gpus)),
            ],
            dict(os.environ),
            Path.home(),
            self.node.ndir / "runners" / f"{job.run_set_id}.{job.jobkey}.log",
        )
        start = starttime(pid)
        owner: dict[str, Any] = {
            "node": self.node.host,
            "pid": pid,
            "start": start,
            "boot_id": self.node.boot,
            "gpus": gpus,
            "t": now,
        }
        if slots:
            owner["slots"] = slots
        store.write_owner(job.jobkey, owner)
        self.jobs.track(pid, job)
        self.holds.record_job(gpus, job, pid, start)
        self.waiting_since.pop((job.run_set_id, job.jobkey), None)
        logger.info("started {} on gpus {} (pid {})", job.jobkey, gpus, pid)
        self.emit(
            EventKind.JOB_STARTED,
            run_set=job.run_set_id,
            job=job.jobkey,
            gpus=gpus,
            attempt=attempt,
            from_holds=list(from_holds),
            shared=list(shared),
        )
        return True

    def finish_run_sets(self, now: float) -> None:
        """Mark the run-sets that have ended and record `run_set_finished`.

        Of several nodes, the one that creates a run-set's marker records
        the event.
        """
        for rs, store in open_queues(self.node.paths.bus):
            counts = store.mark_done(now)
            if counts is not None:
                self.emit(EventKind.RUN_SET_FINISHED, run_set=rs, counts=counts)

    def alert_silent_nodes(self, now: float) -> None:
        """Report nodes that stopped sending heartbeats while owning claims."""
        for host in self.node.fleet.nodes:
            if host == self.node.host:
                continue
            beat = self.node.bus.last_heartbeat(host)
            if beat is None or now - beat < NODE_SILENT_S:
                continue
            claims = unfinished_claims(self.node.paths.bus, host)
            if claims:
                self.emit(
                    EventKind.NODE_SILENT,
                    "ALERT",
                    "node silent with unfinished claims",
                    dedupe_s=3600,
                    dedupe_key=host,
                    node=host,
                    silent_min=round((now - beat) / 60),
                    claims=len(claims),
                )

    def publish(
        self,
        samples: list[GpuSample],
        states: dict[int, GpuState],
        now: float,
        error: str = "",
    ) -> None:
        """Write heartbeat, GPU snapshot, leases and running jobs."""
        node, policy = self.node, self.node.policy
        user = current_user()
        node.save(
            "heartbeat.json",
            {
                "host": node.host,
                "server_t": now,
                "local_t": time.time(),
                "pid": os.getpid(),
                "boot_id": node.boot,
                "load1": os.getloadavg()[0],
                "ncpu": os.cpu_count(),
                "error": error,
                "cpu_used": self.jobs.cpu_used(),
                "max_cpu_threads": policy.max_cpu_threads,
            },
        )
        node.save(
            "gpus.json",
            {
                "server_t": now,
                "gpus": [
                    {
                        "index": s.index,
                        "uuid": s.uuid,
                        "mem_used_mib": s.mem_used_mib,
                        "mem_total_mib": s.mem_total_mib,
                        "util_pct": s.util_pct,
                        "procs_mine": sum(o == user for o in s.owners),
                        "procs_other": sum(o != user for o in s.owners),
                        "pids_mine": [
                            p
                            for p, o in zip(s.pids, s.owners, strict=True)
                            if o == user
                        ],
                        "state": states.get(
                            s.index, GpuState.BUSY_UNKNOWN
                        ).value,
                        "usable": s.index in policy.gpus,
                        "forbidden": s.index in policy.forbidden,
                    }
                    for s in samples
                ],
            },
        )
        self._save_leases()
        node.save(
            "jobs_running.json",
            {
                "server_t": now,
                "jobs": [
                    {"pid": p, "run_set": rs, "job": k, "cpus": c}
                    for p, (rs, k, c) in sorted(self.jobs.runners.items())
                ],
            },
        )

    def one_pass(self) -> None:
        """One full scheduling pass.

        When the GPUs cannot be sampled, none has a state: the pass starts
        no GPU job and grants no hold, and does the rest.
        """
        now = self.node.bus.server_now()
        error = ""
        try:
            states, samples = self.gpu_states()
        except SmiError as err:
            states, samples, error = {}, [], str(err)
            self.emit(
                EventKind.SMI_FAILED,
                "ALERT",
                "nvidia-smi failed; not scheduling GPU jobs",
                dedupe_s=3600,
                error=error,
            )
        by_gpu = {s.index: s for s in samples}
        self.holds.reconcile(now)
        self.handle_requests(states, by_gpu, now, gpus_known=not error)
        self.jobs.reap(now)
        self.jobs.escalate_cancels(now)
        self.finish_run_sets(now)
        reserved = self.schedule(states, by_gpu, now)
        self.holds.fill_wants(
            states, by_gpu, now, reserved.gpus if reserved else ()
        )
        self.alert_silent_nodes(now)
        self.publish(samples, states, now, error)


def _load_leases(ndir: Path) -> dict[int, Lease]:
    raw = read_json_or_none(ndir / "leases.json") or {}
    out = {}
    for g, d in raw.get("leases", {}).items():
        d["state"] = LeaseState(d["state"])
        out[int(g)] = Lease(**d)
    return out


def code_rev() -> str:
    """Git HEAD of the labkit checkout this labd runs from ('' if unknown)."""
    out = subprocess.run(
        ["git", "-C", str(labkit_root()), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def run_forever() -> int:
    """Daemon entry point (single instance per node: flock + process scan).

    Re-executes itself when the labkit checkout moves to a new commit, so a
    pushed fix reaches every node's labd within one pass.
    """
    paths = LabPaths.current()
    paths.shm.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_fd = os.open(paths.shm / "labd.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    if other_pids_running("labkit.daemon.labd"):
        return 0
    host = hostname()
    ndir = Bus(paths.bus).node_dir(host)
    ndir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(ndir / "labd.log", rotation="20 MB", retention=3, enqueue=False)
    stop = False

    def _stop(_s: int, _f: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    d = Labd(load_fleet(), host, paths)
    rev = code_rev()
    logger.info(
        "labd ({}) started on {} (pid {})",
        rev[:7],
        host,
        os.getpid(),
    )
    while not stop:
        if rev and code_rev() not in ("", rev):
            logger.info("labkit moved past {}; re-executing labd", rev[:7])
            os.execv(
                sys.executable, [sys.executable, "-m", "labkit.daemon.labd"]
            )
        t0 = time.monotonic()
        try:
            d.node.fleet = load_fleet()
            d.node.policy = d.node.fleet.node(host)
            d.one_pass()
        except Exception:
            logger.exception("pass failed")
        while not stop and time.monotonic() - t0 < PASS_INTERVAL_S:
            time.sleep(1.0)
    logger.info("labd stopping (runners and holders keep running)")
    return 0


if __name__ == "__main__":
    sys.exit(run_forever())

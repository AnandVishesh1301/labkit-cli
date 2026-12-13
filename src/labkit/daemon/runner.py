"""Job runner: executes one claimed job attempt and finalizes it.

Spawned detached by labd after it claimed the job, so it survives labd
restarts. It is the only writer of the job's attempts/result files while it
holds the claim. Sequence: take node-local GPU slot locks -> ensure the venv
for this path namespace -> run the job (nice'd, logged, ended at its time
limit) -> decide retry -> write result (final) or release the claim (retry).
A runner whose claim no longer names it writes nothing. The job gets SIGTERM
if its runner dies, so it never runs on without the runner that records it.
SIGTERM to the runner cancels the job; SIGUSR1 makes it yield: the job gets
SIGTERM, is killed if it is still there CANCEL_GRACE_S later, and is queued
again without using an attempt.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from labkit.domain.events import EventKind
from labkit.domain.jobs import (
    CANCEL_GRACE_S,
    EXIT_CANCELLED,
    EXIT_LOST,
    EXIT_RETRY,
    EXIT_TIME_LIMIT,
    EXIT_YIELDED,
    RetryDecision,
    backoff_s,
    retry_decision,
)
from labkit.domain.runset import PYTHON_PLACEHOLDER
from labkit.domain.schedule import packs
from labkit.io.atomic_io import open_append, read_json_or_none
from labkit.io.bus_io import Bus
from labkit.io.env_io import (
    LabPaths,
    expand_home,
    hostname,
    load_fleet,
    local_root,
    pathns,
)
from labkit.io.pin_io import ensure_venv, venv_dir
from labkit.io.proc_io import (
    kill_tree,
    parent_death_preexec,
    signal_group,
    starttime,
)
from labkit.io.queue_io import QueueStore

OOM_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
)
POLL_S = 5.0
_child: subprocess.Popen[bytes] | None = None
_cancelled = False
_yielded = False
_yield_sent = False
_killed = False


def _on_term(_sig: int, _frm: object) -> None:
    global _cancelled
    _cancelled = True
    if _child is not None and _child.poll() is None and not _yield_sent:
        os.killpg(_child.pid, signal.SIGTERM)


def _on_yield(_sig: int, _frm: object) -> None:
    global _yielded
    if _cancelled:
        return
    if _child is None or _child.poll() is None:
        _yielded = True
        _stop_for_yield()


def _stop_for_yield() -> None:
    """SIGTERM the job once; the alarm kills it CANCEL_GRACE_S later."""
    global _yield_sent
    if _child is None or _yield_sent:
        return
    _yield_sent = True
    signal_group(_child.pid, signal.SIGTERM)
    signal.setitimer(signal.ITIMER_REAL, CANCEL_GRACE_S)


def _on_alarm(_sig: int, _frm: object) -> None:
    global _killed
    if _child is not None and _child.poll() is None:
        _killed = True
        kill_tree(_child.pid)


def _flock(path: Path, how: int) -> int | None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, how | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def _lock_gpus(shm: Path, gpus: list[int], max_jobs: int = 1) -> list[int]:
    """Take this user's node-local locks of the job's GPUs.

    A job that has its GPUs to itself (`max_jobs` 1) locks `gpu<g>.lock`
    exclusively, as holders do. A packed job locks it shared and takes one
    of `max_jobs` slot locks `gpu<g>.slot<s>.lock`, so packed jobs share a
    GPU with each other only.

    Raises:
        BlockingIOError: A lock is taken.
    """
    fds: list[int] = []
    how = fcntl.LOCK_EX if max_jobs == 1 else fcntl.LOCK_SH
    for g in gpus:
        fd = _flock(shm / f"gpu{g}.lock", how)
        if fd is not None and max_jobs > 1:
            fds.append(fd)
            fd = next(
                (
                    f
                    for s in range(max_jobs)
                    if (
                        f := _flock(shm / f"gpu{g}.slot{s}.lock", fcntl.LOCK_EX)
                    )
                    is not None
                ),
                None,
            )
        if fd is None:
            for f in fds:
                os.close(f)
            raise BlockingIOError(f"gpu {g} slot lock busy")
        fds.append(fd)
    return fds


def _oom_in(log: Path) -> bool:
    try:
        with log.open("rb") as fh:
            fh.seek(max(0, log.stat().st_size - 65536))
            tail = fh.read().decode(errors="replace")
    except FileNotFoundError:
        return False
    return any(m in tail for m in OOM_MARKERS)


def supervise(
    child: subprocess.Popen[bytes],
    log: Path,
    time_limit_h: float | None,
    stall_after_min: float | None,
    warn: Callable[..., None],
    poll_s: float = POLL_S,
    grace_s: float = CANCEL_GRACE_S,
) -> int:
    """Wait for the job; end it at its time limit and report a quiet log.

    At the time limit the job's process group gets SIGTERM; a job still
    there `grace_s` later has its process tree killed. A log that has not
    grown for `stall_after_min` is reported once, and again only after it
    has grown; the job is never signalled for it.

    Args:
        child: The job, leader of its own process group.
        log: The attempt's log.
        time_limit_h: Hours the attempt may run (None = no limit).
        stall_after_min: Minutes without log growth that count as a stall
            (None = not watched).
        warn: `warn(kind, msg, **fields)` records a WARN event of the
            attempt.
        poll_s: Seconds between checks.
        grace_s: Seconds between SIGTERM and the kill.

    Returns:
        The job's exit code, or EXIT_TIME_LIMIT if the limit ended it.
    """
    if time_limit_h is None and stall_after_min is None:
        return child.wait()
    started = quiet_since = time.monotonic()
    size: int | None = None
    reported = False
    while True:
        try:
            return child.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            now = time.monotonic()
        if time_limit_h is not None and now - started >= time_limit_h * 3600:
            warn(
                EventKind.JOB_TIME_LIMIT,
                "time limit reached; job terminated",
                limit_h=time_limit_h,
            )
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                kill_tree(child.pid)
                child.wait()
            return EXIT_TIME_LIMIT
        if stall_after_min is None:
            continue
        try:
            grown = log.stat().st_size
        except OSError:
            logger.exception("cannot stat {}", log)
            continue
        if grown != size:
            size, quiet_since, reported = grown, now, False
        elif not reported and now - quiet_since >= stall_after_min * 60:
            reported = True
            warn(
                EventKind.JOB_STALLED,
                "job log has stopped growing",
                quiet_min=round((now - quiet_since) / 60, 1),
                log=str(log),
            )


def run_attempt(
    store: QueueStore, key: str, gpus: list[int], attempt: int, host: str
) -> tuple[int, Path]:
    """Run one attempt; return (rc, log path)."""
    global _child
    paths = LabPaths.current()
    fleet = load_fleet()
    policy = fleet.node(host)
    job = store.job(key)
    log = store.log_path(key, attempt, host)
    log.parent.mkdir(parents=True, exist_ok=True)

    def warn(kind: EventKind, msg: str, **fields: Any) -> None:
        Bus(paths.bus).append_event(
            host,
            kind,
            "WARN",
            msg,
            run_set=job.run_set_id,
            job=key,
            attempt=attempt,
            **fields,
        )

    max_jobs = policy.max_jobs_per_gpu if packs(job.requirements, policy) else 1
    try:
        fds = _lock_gpus(paths.shm, gpus, max_jobs)
    except BlockingIOError:
        with open_append(log) as fh:
            fh.write("gpu slot lock busy; requeue\n")
        return EXIT_RETRY, log
    try:
        env = {**os.environ}
        job_env = dict(job.env)
        cwd = job.cwd
        repin = read_json_or_none(store.root / "repin.json")
        if repin is not None:
            cwd = job_env["LAB_PIN"] = repin["pin"]
            job_env["LAB_CODE_PIN_SHA"] = repin["code_sha"]
            job_env["LAB_UV_LOCK_SHA256"] = repin["uv_lock_sha256"]
        for k, v in job_env.items():
            env[k] = str(expand_home(v)) if v.startswith("~/") else v
        pin = expand_home(cwd)
        lock_hash = job_env["LAB_UV_LOCK_SHA256"]
        project = job.env["LAB_PROJECT"]
        venv = venv_dir(paths.venvs, project, lock_hash, pathns())
        with open_append(log) as fh:
            fh.write(
                f"=== node={host} gpus={gpus} job={key} attempt={attempt} "
                f"pin={job_env.get('LAB_CODE_PIN_SHA')} venv={venv} "
                f"start={time.strftime('%Y-%m-%dT%H:%M:%S%z')} ===\n"
            )
        ensure_venv(pin, venv, lock_hash)
        nfs_cell = expand_home(job.env["LAB_CELL_DIR_NFS"])
        nfs_cell.mkdir(parents=True, exist_ok=True)
        root = local_root(fleet, host)
        if root is not None and policy.heavy_outputs:
            local_cell = root / nfs_cell.relative_to(paths.labdata)
            local_cell.mkdir(parents=True, exist_ok=True)
            env["LAB_CELL_DIR_LOCAL"] = str(local_cell)
        else:
            env["LAB_CELL_DIR_LOCAL"] = ""
        threads = str(max(1, job.requirements.cpus))
        env.update(
            LAB_NODE=host,
            LAB_JOBKEY=key,
            LAB_ATTEMPT=str(attempt),
            CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
            OMP_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            PYTHONPATH=f"{pin / 'src'}:{pin}",
            PYTHONUNBUFFERED="1",
        )
        env.update(job.requirements.job_env())
        argv = [
            str(venv / "bin" / "python")
            if a == PYTHON_PLACEHOLDER
            else (str(expand_home(a)) if a.startswith("~/") else a)
            for a in job.argv
        ]
        nice = fleet.defaults.job_nice
        if _cancelled:
            with open_append(log) as fh:
                fh.write("cancelled before start\n")
            return EXIT_CANCELLED, log
        if _yielded:
            with open_append(log) as fh:
                fh.write("yielded before start\n")
            return EXIT_YIELDED, log
        with open_append(log, "ab") as fh:
            _child = subprocess.Popen(
                ["nice", "-n", str(nice), *argv],
                cwd=pin,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=parent_death_preexec(),
            )
            if _cancelled:  # SIGTERM arrived while spawning
                os.killpg(_child.pid, signal.SIGTERM)
            elif _yielded:  # SIGUSR1 arrived while spawning
                _stop_for_yield()
            rc = supervise(
                _child, log, job.time_limit_h, job.stall_after_min, warn
            )
            signal.setitimer(signal.ITIMER_REAL, 0)
        if _cancelled:
            rc = EXIT_CANCELLED
        elif _yielded:
            with open_append(log) as fh:
                killed = ", killed after the grace" if _killed else ""
                fh.write(f"yielded its GPUs (job exit code {rc}{killed})\n")
            rc = EXIT_YIELDED
        return rc, log
    except Exception:
        logger.exception("runner setup failed for {}", key)
        with open_append(log) as fh:
            fh.write(traceback.format_exc())
        return 1, log
    finally:
        for f in fds:
            os.close(f)


def finalize(
    store: QueueStore,
    bus: Bus,
    key: str,
    rc: int,
    log: Path,
    host: str,
    gpus: list[int],
    started: float,
    logged_on: str = "",
    killed: bool = False,
) -> RetryDecision:
    """Apply the retry policy: write the result or release the claim.

    Either way the job's cap slots are freed. The attempt ran on `host`;
    its end is recorded in the event log of `logged_on` (default: `host`).
    `killed` tells that a yielding job was killed after the grace.
    """
    logged_on = logged_on or host
    job = store.job(key)
    if store.result(key) is not None:  # finalized earlier; claim stays
        return RetryDecision.FINAL
    owner = store.owner(key) or {}
    att = store.attempts(key)
    tempfail = rc == EXIT_RETRY
    yielded = rc == EXIT_YIELDED
    attempt = att["attempt"] + (0 if tempfail or yielded else 1)
    tempfails = att["tempfails"] + (1 if tempfail else 0)
    counters = {"attempt": attempt, "tempfails": tempfails}
    yields = att.get("yields", 0) + (1 if yielded else 0)
    if yields:
        counters["yields"] = yields
    decision = retry_decision(rc, attempt, job.max_attempts, tempfails)
    oom = rc != 0 and not yielded and _oom_in(log)
    now = bus.server_now()
    what = {"run_set": job.run_set_id, "job": key}
    ended = {
        **what,
        "rc": rc,
        "attempt": att["attempt"] + 1,
        "duration_s": round(now - started, 1),
        "oom": oom,
    }
    if yielded:
        ended["killed"] = killed
    if decision is RetryDecision.FINAL:
        store.write_attempts(key, {**counters, "not_before": 0.0})
        store.write_result(
            key,
            {
                "key": key,
                "rc": rc,
                "node": host,
                "gpus": gpus,
                "attempt": attempt,
                "start": started,
                "end": now,
                "log": str(log),
                "oom": oom,
            },
        )
        # Keep the claim: mkdir on it is authoritative on the NFS server, so no
        # node with a stale negative lookup cache can claim a finished job.
        store.free_slots(key, owner.get("slots", ()))
        store.write_owner(key, {**owner, "finished_at": now})
        bus.append_event(logged_on, EventKind.JOB_FINISHED, **ended, final=True)
        if rc not in (0, EXIT_CANCELLED):
            bus.append_event(
                logged_on,
                EventKind.JOB_FAILED_FINAL,
                "ALERT",
                "job failed (final)",
                **what,
                rc=rc,
                oom=oom,
                attempt=attempt,
                log=str(log),
            )
    else:
        if yielded:
            delay = 0.0
        else:
            delay = 30.0 if tempfail else backoff_s(attempt)
        store.write_attempts(
            key,
            {
                **counters,
                "not_before": now + delay,
                "last": {"rc": rc, "node": host, "gpus": gpus},
            },
        )
        store.free_slots(key, owner.get("slots", ()))
        store.release_claim(key)
        bus.append_event(
            logged_on, EventKind.JOB_FINISHED, **ended, final=False
        )
        if tempfail:
            bus.append_event(
                logged_on, EventKind.JOB_REQUEUED, **what, delay_s=delay
            )
        elif not yielded:
            bus.append_event(
                logged_on,
                EventKind.JOB_RETRY,
                **what,
                rc=rc,
                attempt=attempt,
                delay_s=delay,
                oom=oom,
            )
        if oom:
            bus.append_event(
                logged_on,
                EventKind.JOB_OOM_RETRY,
                "WARN",
                "job OOM; retrying",
                **what,
                attempt=attempt,
                log=str(log),
            )
    return decision


def finalize_lost(
    store: QueueStore,
    bus: Bus,
    key: str,
    own: dict[str, Any],
    now: float,
    rc: int = EXIT_LOST,
    logged_on: str = "",
) -> RetryDecision:
    """Finalize the attempt of a runner that is gone.

    Args:
        store: The job's queue.
        bus: The bus.
        key: The job.
        own: The owner record of its claim.
        now: NFS server time.
        rc: Exit code recorded for the attempt.
        logged_on: As in `finalize`.
    """
    host = own["node"]
    return finalize(
        store,
        bus,
        key,
        rc,
        store.log_path(key, store.attempts(key)["attempt"] + 1, host),
        host,
        own.get("gpus", []),
        own.get("t", now),
        logged_on,
    )


def _owns_claim(store: QueueStore, key: str, host: str) -> bool:
    own = store.owner(key) or {}
    me = os.getpid()
    return (own.get("node"), own.get("pid"), own.get("start")) == (
        host,
        me,
        starttime(me),
    )


def main() -> int:
    """Entry point: `python -m labkit.daemon.runner`."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-set", required=True)
    ap.add_argument("--jobkey", required=True)
    ap.add_argument("--gpus", default="")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGUSR1, _on_yield)
    signal.signal(signal.SIGALRM, _on_alarm)
    host = hostname()
    bus = Bus(LabPaths.current().bus)
    store = QueueStore(bus.queue_dir(a.run_set))
    gpus = [int(g) for g in a.gpus.split(",") if g]
    deadline = time.monotonic() + 60.0
    while not _owns_claim(store, a.jobkey, host):
        if time.monotonic() > deadline:
            logger.error(
                "labd never recorded this runner as owner of {}", a.jobkey
            )
            return 1
        time.sleep(0.5)
    started = bus.server_now()
    attempt = store.attempts(a.jobkey)["attempt"] + 1
    rc, log = run_attempt(store, a.jobkey, gpus, attempt, host)
    if not _owns_claim(store, a.jobkey, host):
        logger.error(
            "the claim of {} no longer names this runner; nothing recorded",
            a.jobkey,
        )
        return 1
    finalize(store, bus, a.jobkey, rc, log, host, gpus, started, killed=_killed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""`lab`: the fleet CLI (thin; logic lives in domain/, io/, daemon/)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from labkit.domain.events import (
    LEVELS,
    EventKind,
    format_event,
    select_events,
    since_time,
)
from labkit.domain.fleet import FleetConfigError
from labkit.domain.hold_wants import PENDING_MAX_H, want_from_json
from labkit.domain.jobs import JobState, RetryDecision
from labkit.domain.manifest import StaleRunSetError
from labkit.domain.meta import After, parse_after
from labkit.domain.runset import RunSetSpecError
from labkit.io.atomic_io import read_json_or_none
from labkit.io.bus_io import HOLD_WANTS_FILE, Bus
from labkit.io.env_io import LabPaths, hostname, labkit_root, load_fleet
from labkit.io.pin_io import PinError
from labkit.io.queue_io import QueueStore, list_run_sets, reopen
from labkit.workflows.archive import ArchiveError, archive_run_set
from labkit.workflows.bootstrap import (
    LauncherError,
    install_cron,
    link_launcher,
    start_labd,
    stop_labd,
)
from labkit.workflows.doctor import node_checks
from labkit.workflows.events import merged_events
from labkit.workflows.init_project import InitError
from labkit.workflows.submit import SubmitError
from labkit.workflows.wait import (
    EXIT_FAILED,
    EXIT_NO_QUEUE,
    EXIT_TIMEOUT,
    wait_run_set,
)

STALE_HEARTBEAT_S = 180.0
LEASE_KEYS = (
    "hold_id",
    "label",
    "mem_gb",
    "reserve_gb",
    "pid",
    "jobkey",
    "expires_at",
)
REFUSALS = (
    ArchiveError,
    FleetConfigError,
    InitError,
    PinError,
    RunSetSpecError,
    StaleRunSetError,
    SubmitError,
)
WAIT_VERDICTS = {
    0: "ok",
    EXIT_FAILED: "failed",
    EXIT_NO_QUEUE: "no queue",
    EXIT_TIMEOUT: "timeout",
}


def _bus() -> Bus:
    return Bus(LabPaths.current().bus)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _wait_outcome(
    bus: Bus, host: str, rid: str, timeout_s: float
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = bus.request_outcome(host, rid)
        if out is not None:
            return out
        time.sleep(2.0)
    return None


def cmd_daemon(a: argparse.Namespace) -> int:
    """Start labd (detached) unless it already runs; or run in foreground."""
    if a.foreground:
        from labkit.daemon.labd import run_forever

        return run_forever()
    paths = LabPaths.current()
    host = hostname()
    if a.stop:
        pid, stopped = stop_labd(Bus(paths.bus), host)
        if stopped:
            print(f"sent SIGTERM to labd {pid} on {host}")
        else:
            print(f"no labd of mine at heartbeat pid {pid} on {host}")
        return 0
    start_labd(paths, host)
    return 0


def _node_status(bus: Bus, host: str, now: float) -> dict[str, Any]:
    nd = bus.node_dir(host)
    hb = read_json_or_none(nd / "heartbeat.json") or {}
    gpus = (read_json_or_none(nd / "gpus.json") or {}).get("gpus", [])
    saved = read_json_or_none(nd / "leases.json") or {}
    leases, packed = saved.get("leases", {}), saved.get("packed", {})
    jobs = (read_json_or_none(nd / "jobs_running.json") or {}).get("jobs", [])
    age = now - hb.get("server_t", 0)
    return {
        "host": host,
        "alive": age < STALE_HEARTBEAT_S,
        "age_s": round(age),
        "load1": hb.get("load1"),
        "error": hb.get("error", ""),
        "gpus": gpus,
        "leases": leases,
        "packed": packed,
        "jobs": jobs,
        "cpu_used": hb.get("cpu_used"),
        "max_cpu": hb.get("max_cpu_threads"),
    }


def cmd_status(a: argparse.Namespace) -> int:
    """Fleet table from the bus files."""
    bus = _bus()
    fleet = load_fleet()
    now = bus.server_now()
    nodes = [a.node] if a.node else list(fleet.nodes)
    if a.json:
        _print([_node_status(bus, h, now) for h in nodes])
        return 0
    sym = {"free": ".", "mine": "M", "foreign": "X", "busy_unknown": "?"}
    print(
        f"{'NODE':10} {'LABD':6} {'GPUS':48} HOLDS/JOBS\n"
        "  (. free, M mine, X other user, ? busy, H held, J my job, "
        "J3 three packed jobs of mine; [n] usable)"
    )
    for h in nodes:
        s = _node_status(bus, h, now)
        cells = []
        for g in s["gpus"]:
            c = sym.get(g["state"], "?")
            if g["index"] in {int(k) for k in s["leases"]}:
                st = s["leases"][str(g["index"])]["state"]
                c = "H" if st == "held" else "J"
            elif s["packed"].get(str(g["index"])):
                c = f"J{len(s['packed'][str(g['index'])])}"
            cells.append(
                f"[{g['index']}{c}]" if g["usable"] else f" {g['index']}{c} "
            )
        if s["alive"]:
            live = "up"
        elif not s["gpus"] and s["age_s"] > 10**8:
            live = "never"
        else:
            live = "DOWN"
        held = sum(1 for lz in s["leases"].values() if lz["state"] == "held")
        print(
            f"{h:10} {live:6} {''.join(cells):48} {held}H/{len(s['jobs'])}J"
            + (f"  last heartbeat {s['age_s']}s ago" if live == "DOWN" else "")
            + (f"  ERR {s['error']}" if s["error"] else "")
        )
        if a.mem:
            print(
                "           "
                + " ".join(
                    f"{g['index']}:"
                    f"{(g['mem_total_mib'] - g['mem_used_mib']) / 1024:.0f}G/"
                    f"{g['util_pct']}%"
                    for g in s["gpus"]
                )
            )
    if a.runs:
        _runs(bus)
    return 0


def _run_rows(bus: Bus, archived: bool = False) -> list[dict[str, Any]]:
    rows = []
    for rs in list_run_sets(bus.root, archived):
        store = QueueStore(
            bus.archive_dir(rs) if archived else bus.queue_dir(rs)
        )
        meta = store.meta()
        rows.append(
            {
                "run_set": rs,
                **({"archived": True} if archived else {}),
                "paused": bus.pause_file(rs).exists(),
                "priority": meta.priority,
                "max_running": meta.max_running,
                "stage_max_running": dict(meta.stage_max_running),
                **store.summary(),
            }
        )
    return rows


def _runs(bus: Bus, archived: bool = False) -> None:
    print(
        f"\n{'RUN SET':40} {'PAUSED':6} {'PRIO':>4} "
        + " ".join(f"{s.value[:7]:>7}" for s in JobState)
    )
    for row in _run_rows(bus, archived):
        paused = "yes" if row["paused"] else ""
        print(
            f"{row['run_set']:40} {paused:6} {row['priority']:>4} "
            + " ".join(f"{row[s.value]:>7}" for s in JobState)
        )


def cmd_runs(a: argparse.Namespace) -> int:
    """Per run-set job-state counts."""
    bus = _bus()
    if a.json:
        _print(_run_rows(bus, a.archived))
    else:
        _runs(bus, a.archived)
    return 0


def _job_rows(store: QueueStore) -> list[dict[str, Any]]:
    meta = store.meta()
    chain = store.chain(meta.after)
    rows = []
    for k in store.jobkeys():
        job = store.job(k)
        state = store.state(k, job, chain)
        own, res = store.owner(k), store.result(k)
        att = store.attempts(k)
        waits = state in (JobState.PENDING, JobState.BLOCKED)
        rows.append(
            {
                "job": k,
                "state": state.value,
                "node": (res or own or {}).get("node", ""),
                "gpus": (res or own or {}).get("gpus", []),
                "attempt": att["attempt"],
                "yields": att.get("yields", 0),
                "rc": None if res is None else res["rc"],
                "max_running": meta.max_running,
                "stage_max_running": meta.stage_max_running.get(job.stage),
                "note": chain.reason if waits else "",
            }
        )
    return rows


def cmd_ps(a: argparse.Namespace) -> int:
    """Jobs of one run-set with state, node and attempts."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    rows = _job_rows(store)
    if a.json:
        _print(rows)
        return 0
    for row in rows:
        rc = "" if row["rc"] is None else f"rc={row['rc']}"
        yields = f"yields={row['yields']} " if row["yields"] else ""
        note = f" ({row['note']})" if row["note"] else ""
        print(
            f"{row['job']:50} {row['state']:8} {row['node']:10} "
            f"att={row['attempt']} {yields}{rc}{note}"
        )
    return 0


def cmd_logs(a: argparse.Namespace) -> int:
    """Print the newest log of a job."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    logs = sorted(
        (store.root / "logs").glob(f"{a.jobkey}.*.log"), key=os.path.getmtime
    )
    if not logs:
        print("no logs yet")
        return 1
    lines = logs[-1].read_text(errors="replace").splitlines()
    print(f"== {logs[-1]}")
    print("\n".join(lines[-a.tail :]))
    return 0


def _after(text: str) -> After:
    try:
        return parse_after(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def cmd_submit(a: argparse.Namespace) -> int:
    """Validate, pin, test and enqueue a run-set spec."""
    from labkit.workflows.submit import SubmitOptions, submit

    opts = SubmitOptions(
        Path(a.spec),
        a.dev,
        a.no_tests,
        a.dry_run,
        tuple(a.after),
        code_sha=a.code_sha,
    )
    _print(submit(opts))
    return 0


def cmd_reconcile(a: argparse.Namespace) -> int:
    """Audited re-pin of a run-set's not-yet-started jobs."""
    from labkit.workflows.submit import reconcile

    _print(reconcile(a.run_set, a.project, a.new_sha, a.reason, a.dry_run))
    return 0


def cmd_pause(a: argparse.Namespace) -> int:
    """Pause (or resume) a run-set, or ALL; `--now` also yields its jobs."""
    if a.now and (a.resume or a.run_set == "ALL"):
        print(
            "lab pause: --now needs one run-set, no --resume", file=sys.stderr
        )
        return 2
    if not a.resume and a.run_set != "ALL" and _queued(a) is None:
        return EXIT_NO_QUEUE
    bus, host = _bus(), hostname()
    if a.resume:
        bus.pause_file(a.run_set).unlink(missing_ok=True)
        kind = EventKind.RUN_SET_RESUMED
        print(f"resumed {a.run_set}")
    else:
        bus.pause(a.run_set, f"paused by {host} at {time.time()}: {a.reason}")
        kind = EventKind.RUN_SET_PAUSED
        if a.now:
            for h in load_fleet().nodes:
                bus.submit_request(h, "yield", {"run_set_id": a.run_set})
            print(
                f"paused {a.run_set}; its running jobs stop (SIGTERM) and "
                "are queued again without using an attempt"
            )
        else:
            print(
                f"paused {a.run_set} (running jobs finish; nothing new starts)"
            )
    bus.append_event(host, kind, run_set=a.run_set, reason=a.reason)
    return 0


def _queued(a: argparse.Namespace) -> QueueStore | None:
    bus = _bus()
    archived = getattr(a, "archived", False)
    store = QueueStore(
        bus.archive_dir(a.run_set) if archived else bus.queue_dir(a.run_set)
    )
    if store.jobkeys():
        return store
    hint = (
        " (it is archived: lab ps --archived)"
        if not archived and bus.archive_dir(a.run_set).is_dir()
        else ""
    )
    print(f"lab {a.cmd}: {a.run_set} has no queue{hint}", file=sys.stderr)
    return None


def cmd_archive(a: argparse.Namespace) -> int:
    """Move an ended run-set's queue to the archive."""
    counts = archive_run_set(_bus(), a.run_set)
    shown = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"archived {a.run_set} ({shown})")
    return 0


def _has_jobs(
    a: argparse.Namespace, store: QueueStore, keys: list[str]
) -> bool:
    unknown = sorted(set(keys) - set(store.jobkeys()))
    if unknown:
        jobs = ", ".join(unknown)
        print(f"lab {a.cmd}: {a.run_set} has no job {jobs}", file=sys.stderr)
    return not unknown


def cmd_priority(a: argparse.Namespace) -> int:
    """Change the priority of a queued run-set."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    store.set_priority(a.priority)
    print(f"{a.run_set}: priority {a.priority}")
    return 0


def _cap(text: str) -> int:
    if text == "none":
        return 0
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"want a count or none, got {text!r}")
    return int(text)


def cmd_limit(a: argparse.Namespace) -> int:
    """Change how many jobs of a run-set, or of one stage, run at once."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    stages = {store.job(k).stage for k in store.jobkeys()}
    if a.stage and a.stage not in stages:
        print(f"lab limit: {a.run_set} has no stage {a.stage}", file=sys.stderr)
        return 2
    store.set_max_running(a.max_running, a.stage or "")
    what = f"{a.run_set} stage {a.stage}" if a.stage else a.run_set
    print(f"{what}: max_running {a.max_running or 'none'}")
    return 0


def cmd_cancel(a: argparse.Namespace) -> int:
    """Cancel the pending jobs of a run-set, then its running ones."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    if a.jobkey and not _has_jobs(a, store, [a.jobkey]):
        return 2
    bus, host = _bus(), hostname()
    # First: a job a node claimed instead runs when the request reaches it.
    withdrawn = store.withdraw(a.jobkey or "", bus.server_now())
    for key in withdrawn:
        bus.append_event(
            host, EventKind.JOB_CANCELLED, run_set=a.run_set, job=key
        )
    if withdrawn:
        print(f"cancelled {len(withdrawn)} pending job(s)")
    for h in load_fleet().nodes:
        bus.submit_request(
            h, "cancel", {"run_set_id": a.run_set, "jobkey": a.jobkey}
        )
    print("cancel requested on all nodes")
    return 0


def cmd_requeue(a: argparse.Namespace) -> int:
    """Drop the result of failed (or given) jobs so they run again."""
    store = _queued(a)
    if store is None:
        return EXIT_NO_QUEUE
    if not _has_jobs(a, store, a.jobkeys):
        return 2
    keys = a.jobkeys or [
        k for k in store.jobkeys() if store.state(k) is JobState.FAILED
    ]
    for k in keys:
        store.requeue(k)
    reopen(_bus().root, a.run_set)
    print(f"requeued {len(keys)}")
    return 0


def cmd_takeover(a: argparse.Namespace) -> int:
    """Requeue the jobs a silent node has claimed."""
    from labkit.daemon.takeover import NodeAliveError, takeover

    if a.node not in load_fleet().nodes:
        print(f"lab takeover: unknown node {a.node}", file=sys.stderr)
        return 2
    try:
        taken = takeover(
            _bus(), a.node, a.reason, hostname(), a.run_set, a.dry_run
        )
    except NodeAliveError as err:
        print(f"lab takeover: {err}", file=sys.stderr)
        return 1
    for run_set, key, decision in taken:
        final = decision is RetryDecision.FINAL
        outcome = "failed (no attempts left)" if final else "pending"
        print(f"{run_set} {key}: {outcome}")
    did = "would take over" if a.dry_run else "took over"
    print(f"{did} {len(taken)} job(s) from {a.node}")
    return 0


def cmd_hold(a: argparse.Namespace) -> int:
    """Ask labd on a node to hold GPUs."""
    bus = _bus()
    body = {
        "gpus": [int(g) for g in a.gpus.split(",")] if a.gpus else None,
        "count": a.count,
        "mem_gb": a.mem_gb,
        "ttl_h": a.ttl_h,
        "label": a.label,
        "allow_forbidden": a.allow_forbidden,
        "share": not a.free_only,
        "reserve_gb": a.reserve_gb,
        "max_util": a.max_util,
        "expires_at": bus.server_now() + a.wait_s,
    }
    if a.pending_h is not None:
        body["pending_h"] = a.pending_h
    rid = bus.submit_request(a.node, "hold", body)
    out = _wait_outcome(bus, a.node, rid, a.wait_s)
    _print(out or {"pending": rid, "note": "labd did not answer; it expired"})
    return 0 if out and out.get("ok") else 1


def cmd_release(a: argparse.Namespace) -> int:
    """Release held GPUs on a node."""
    bus = _bus()
    body = {
        "gpus": [int(g) for g in a.gpus.split(",")] if a.gpus else None,
        "hold_id": a.hold_id,
    }
    rid = bus.submit_request(a.node, "release", body)
    _print(_wait_outcome(bus, a.node, rid, a.wait_s) or {"pending": rid})
    return 0


def _lease_rows(bus: Bus) -> list[dict[str, Any]]:
    rows = []
    for h in load_fleet().nodes:
        saved = read_json_or_none(bus.node_dir(h) / "leases.json") or {}
        every = [
            (int(g), lz, False) for g, lz in saved.get("leases", {}).items()
        ] + [
            (int(g), lz, True)
            for g, jobs in saved.get("packed", {}).items()
            for lz in jobs
        ]
        for g, lz, packed in sorted(every, key=lambda x: x[0]):
            rows.append(
                {
                    "host": h,
                    "gpu": g,
                    "state": lz["state"],
                    "shared": lz.get("shared", False),
                    "packed": packed,
                    **{k: lz.get(k) for k in LEASE_KEYS},
                }
            )
    return rows


def _want_rows(bus: Bus) -> list[dict[str, Any]]:
    rows = []
    for h in load_fleet().nodes:
        wants = (
            read_json_or_none(bus.node_dir(h) / HOLD_WANTS_FILE) or {}
        ).get("wants", [])
        for want in map(want_from_json, wants):
            rows.append(
                {
                    "host": h,
                    "state": "pending",
                    "hold_id": want.hold_id,
                    "label": want.label,
                    "remaining": want.remaining,
                    **want.criteria,
                    "left_h": round((want.deadline - time.time()) / 3600, 2),
                }
            )
    return rows


def cmd_holds(a: argparse.Namespace) -> int:
    """All leases and pending hold requests on all nodes."""
    bus = _bus()
    rows, wants = _lease_rows(bus), _want_rows(bus)
    if a.json:
        _print(rows + wants)
        return 0
    for row in rows:
        expires_at = row["expires_at"]
        left = (
            "-"
            if expires_at is None
            else f"{(expires_at - time.time()) / 3600:.1f}h"
        )
        print(
            f"{row['host']:10} gpu{row['gpu']:<2} {row['state']:8} "
            f"hold={row['hold_id']} label={row['label']} "
            f"mem={row['mem_gb']}G reserve={row['reserve_gb']}G "
            f"shared={row['shared']} pid={row['pid']} "
            f"job={row['jobkey']} ttl_left={left}"
        )
    for row in wants:
        left = row["remaining"]
        want = (
            f"count={left}"
            if isinstance(left, int)
            else "gpus=" + ",".join(map(str, left))
        )
        print(
            f"{row['host']:10} {'':5} {'pending':8} hold={row['hold_id']} "
            f"label={row['label']} {want} "
            f"mem={row['mem_gb']}G reserve={row['reserve_gb']}G "
            f"max_util={row['max_util']}% free_only={row['free_only']} "
            f"ttl={row['ttl_h']}h left={row['left_h']:.1f}h"
        )
    return 0


def cmd_events(a: argparse.Namespace) -> int:
    """Every node's events in time order."""
    bus = _bus()
    since = None
    if a.since is not None:
        try:
            since = since_time(a.since, bus.server_now())
        except ValueError as err:
            print(f"lab events: --since: {err}", file=sys.stderr)
            return 2
    events = select_events(
        merged_events(bus, a.follow),
        run_set=a.run_set,
        node=a.node,
        kinds=a.kind or (),
        min_level=a.level,
        since=since,
    )
    for ev in events:
        line = json.dumps(ev, sort_keys=True) if a.json else format_event(ev)
        print(line, flush=True)
    return 0


def cmd_wait(a: argparse.Namespace) -> int:
    """Block until no job of a run-set is pending or running."""
    store = QueueStore(_bus().queue_dir(a.run_set))
    rc, summary = wait_run_set(store, a.timeout, a.interval)
    counts = " ".join(f"{s}={n}" for s, n in summary.items())
    print(f"{a.run_set}: {WAIT_VERDICTS[rc]} ({counts})")
    return rc


def cmd_bootstrap_local(a: argparse.Namespace) -> int:
    """Link the launcher, install this node's crontab entries, start labd."""
    paths = LabPaths.current()
    host = hostname()
    try:
        link_launcher(Path.home(), labkit_root())
    except LauncherError as err:
        print(f"lab bootstrap-local: {err}", file=sys.stderr)
        return 1
    install_cron(paths)
    print(f"crontab installed on {host}; starting labd")
    start_labd(paths, host)
    return 0


def cmd_doctor(_a: argparse.Namespace) -> int:
    """Check this node's environment, labd and crontab entry."""
    bad = 0
    for name, ok, info in node_checks():
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:32} {info}")
    return 1 if bad else 0


def cmd_init_project(a: argparse.Namespace) -> int:
    """Render the project template into a directory (create-only)."""
    from labkit.workflows.init_project import init_project

    rep = init_project(
        labkit_root() / "templates" / "project",
        Path(a.path).resolve(),
        a.name,
        a.package,
    )
    print(f"created {len(rep.created)} files, {len(rep.identical)} identical")
    print("next: uv lock && uv sync && uv run pytest tests/unit -q")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for all subcommands."""
    p = argparse.ArgumentParser(prog="lab", description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("daemon", help="start labd (detached) if not running")
    s.add_argument("--foreground", action="store_true")
    s.add_argument("--stop", action="store_true")
    s.set_defaults(fn=cmd_daemon)

    s = sp.add_parser("status", help="fleet GPU/hold/job table")
    s.add_argument("--node")
    s.add_argument("--runs", action="store_true")
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--mem", action="store_true", help="per GPU: unused GiB / util%%"
    )
    s.set_defaults(fn=cmd_status)

    s = sp.add_parser("runs", help="run-set job counts")
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--archived", action="store_true", help="archived run-sets instead"
    )
    s.set_defaults(fn=cmd_runs)

    s = sp.add_parser("ps", help="jobs of a run-set")
    s.add_argument("run_set")
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--archived", action="store_true", help="read an archived run-set"
    )
    s.set_defaults(fn=cmd_ps)

    s = sp.add_parser(
        "wait",
        help="block until a run-set has ended",
        description="Block until no job of the run-set is pending or running. "
        "Exit code: 0 if every job ended with exit code 0, 1 if any failed "
        "or is blocked, 124 on timeout, 2 if the run-set has no queue. A "
        "paused run-set with pending jobs has not ended: wait keeps waiting.",
    )
    s.add_argument("run_set")
    s.add_argument("--timeout", type=float, help="seconds (default: none)")
    s.add_argument("--interval", type=float, default=10.0)
    s.set_defaults(fn=cmd_wait)

    s = sp.add_parser("logs", help="newest log of a job")
    s.add_argument("run_set")
    s.add_argument("jobkey")
    s.add_argument("--tail", type=int, default=80)
    s.set_defaults(fn=cmd_logs)

    s = sp.add_parser("submit", help="enqueue a run-set spec")
    s.add_argument("spec")
    s.add_argument(
        "--dev",
        action="store_true",
        help="run the working tree (records diff hash)",
    )
    s.add_argument("--no-tests", action="store_true")
    s.add_argument(
        "--dry-run",
        action="store_true",
        help="pin the code, build the environment and run the tests, but "
        "enqueue nothing",
    )
    s.add_argument(
        "--after",
        action="append",
        default=[],
        type=_after,
        metavar="RUN_SET[:any]",
        help="start only when that run-set has ended; unless `:any`, its "
        "failed or blocked jobs block this run-set (repeatable)",
    )
    s.add_argument(
        "--code-sha",
        metavar="SHA",
        help="pin this pushed commit instead of the checkout's HEAD "
        "(uncommitted changes of the checkout are ignored)",
    )
    s.set_defaults(fn=cmd_submit)

    s = sp.add_parser(
        "reconcile", help="audited re-pin of not-yet-started jobs"
    )
    s.add_argument("run_set")
    s.add_argument("--project", required=True)
    s.add_argument("--new-sha", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_reconcile)

    s = sp.add_parser("pause", help="pause a run-set (or ALL)")
    s.add_argument("run_set")
    s.add_argument("--reason", default="")
    s.add_argument("--resume", action="store_true")
    s.add_argument(
        "--now",
        action="store_true",
        help="also stop its running jobs; they are queued again without "
        "using an attempt",
    )
    s.set_defaults(fn=cmd_pause)

    s = sp.add_parser("priority", help="set a run-set's priority")
    s.add_argument("run_set")
    s.add_argument("priority", type=int, help="higher runs first (default 0)")
    s.set_defaults(fn=cmd_priority)

    s = sp.add_parser(
        "limit",
        help="cap how many jobs of a run-set run at once",
        description="Set max_running for a run-set, or for one stage of it, "
        "across all nodes. Running jobs are never stopped: a lower cap "
        "takes effect as they end.",
    )
    s.add_argument("run_set")
    s.add_argument(
        "max_running", type=_cap, metavar="N", help="0 or none = no cap"
    )
    s.add_argument("--stage", help="cap this stage, not the whole run-set")
    s.set_defaults(fn=cmd_limit)

    s = sp.add_parser(
        "cancel", help="cancel pending and running jobs (own processes only)"
    )
    s.add_argument("run_set")
    s.add_argument("--jobkey")
    s.set_defaults(fn=cmd_cancel)

    s = sp.add_parser(
        "archive",
        help="move an ended run-set out of the queue",
        description="Move an ended run-set's queue to the archive, so labd's "
        "pass stops reading it. Refused while a job is pending or running, a "
        "claim has no result, the run-set has no DONE marker, or a queued "
        "run-set waits for it. Read it later with `lab runs --archived` and "
        "`lab ps RUN_SET --archived`.",
    )
    s.add_argument("run_set")
    s.set_defaults(fn=cmd_archive)

    s = sp.add_parser("requeue", help="re-run failed jobs")
    s.add_argument("run_set")
    s.add_argument("jobkeys", nargs="*")
    s.set_defaults(fn=cmd_requeue)

    s = sp.add_parser(
        "takeover",
        help="requeue the jobs a silent node has claimed",
        description="Give up the unfinished claims of a node whose labd has "
        "sent no heartbeat for 10 minutes, so that other nodes run the jobs. "
        "Each job loses the attempt that ran there. Refused (exit code 1) "
        "while the node still sends heartbeats. If the node is in fact up, "
        "a job may run twice until its labd kills the runner that lost its "
        "claim.",
    )
    s.add_argument("node")
    s.add_argument("--run-set", help="only the claims in this run-set")
    s.add_argument("--reason", required=True, help="for the event log")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_takeover)

    s = sp.add_parser("hold", help="hold GPUs on a node")
    s.add_argument("--node", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--gpus")
    g.add_argument("--count", type=int)
    s.add_argument("--mem-gb", type=float, required=True)
    s.add_argument("--ttl-h", type=float)
    s.add_argument("--label", default="")
    s.add_argument("--allow-forbidden", action="store_true")
    s.add_argument(
        "--free-only",
        action="store_true",
        help="only idle GPUs (default: also share GPUs other users occupy)",
    )
    s.add_argument(
        "--reserve-gb",
        type=float,
        help="memory left to other users on a shared GPU (nodes.yaml default)",
    )
    s.add_argument(
        "--max-util",
        type=int,
        default=100,
        help="skip shared GPUs above this utilization percent",
    )
    s.add_argument(
        "--pending-h",
        type=float,
        metavar="H",
        help="do not hold now: keep the request open for H hours (at most "
        f"{PENDING_MAX_H:g}) and hold each GPU once it qualifies",
    )
    s.add_argument(
        "--wait-s",
        type=float,
        default=120,
        help="seconds to wait for labd's answer; labd refuses the request "
        "after that",
    )
    s.set_defaults(fn=cmd_hold)

    s = sp.add_parser(
        "release",
        help="release held GPUs",
        description="Release held GPUs on a node. --hold-id also cancels "
        "that hold's pending request; without --hold-id every pending hold "
        "request of the node is cancelled.",
    )
    s.add_argument("--node", required=True)
    s.add_argument("--gpus")
    s.add_argument("--hold-id")
    s.add_argument("--wait-s", type=float, default=120)
    s.set_defaults(fn=cmd_release)

    s = sp.add_parser("holds", help="all leases and pending hold requests")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_holds)

    s = sp.add_parser("events", help="all nodes' events in time order")
    s.add_argument("--run-set")
    s.add_argument("--node")
    s.add_argument(
        "--kind",
        nargs="+",
        action="extend",
        choices=[k.value for k in EventKind],
        metavar="KIND",
        help="only these kinds (listed in docs/FLEET_PROTOCOLS.md)",
    )
    s.add_argument(
        "--level", choices=LEVELS, help="this level and the more severe ones"
    )
    s.add_argument("--since", help="seconds ago, or an ISO time")
    s.add_argument(
        "--follow", action="store_true", help="keep printing new events"
    )
    s.add_argument("--json", action="store_true", help="one object per line")
    s.set_defaults(fn=cmd_events)

    s = sp.add_parser(
        "bootstrap-local",
        help="install cron + start labd here",
        description="Set this node up: make ~/.local/bin/lab a symlink to "
        "bin/lab of this checkout, install the crontab entries that keep "
        "labd running, and start labd. Refused (exit code 1) when "
        "~/.local/bin/lab is a file, or a link to something other than a "
        "labkit launcher.",
    )
    s.set_defaults(fn=cmd_bootstrap_local)
    sp.add_parser("doctor", help="check this node").set_defaults(fn=cmd_doctor)
    s = sp.add_parser("init-project", help="scaffold a project")
    s.add_argument("path")
    s.add_argument("--name", required=True, help="lowercase-dashes")
    s.add_argument("--package", help="python package (default: name)")
    s.set_defaults(fn=cmd_init_project)
    return p


def main() -> int:
    """CLI entry point."""
    a = build_parser().parse_args()
    try:
        return int(a.fn(a) or 0)
    except REFUSALS as err:
        print(f"lab: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

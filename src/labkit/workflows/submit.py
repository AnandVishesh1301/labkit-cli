"""`lab submit`: run-set spec -> pin -> venv -> tests -> card -> queue."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from labkit.domain.manifest import check_staleness, run_set_card
from labkit.domain.meta import After, RunSetMeta
from labkit.domain.runset import parse_spec, plan_jobs
from labkit.io.atomic_io import (
    atomic_write_json,
    create_only_text,
    read_json,
    read_json_or_none,
    sha256_file,
)
from labkit.io.bus_io import Bus
from labkit.io.env_io import LabPaths, expand_home, pathns, to_home_rel
from labkit.io.pin_io import (
    PinError,
    diff_sha256,
    ensure_pin,
    ensure_venv,
    git,
    has_remote,
    is_dirty,
    is_pushed,
    lock_sha256,
    resolve_sha,
    venv_dir,
)
from labkit.io.queue_io import QueueStore


class SubmitError(RuntimeError):
    """Raised when a launch is refused."""


@dataclass(frozen=True)
class SubmitOptions:
    """Flags of `lab submit`.

    Attributes:
        after: Run-sets that must end before this one starts.
        code_sha: Commit to pin instead of the checkout's HEAD; uncommitted
            changes of the checkout are then irrelevant.
    """

    spec: Path
    dev: bool = False
    no_tests: bool = False
    dry_run: bool = False
    after: tuple[After, ...] = ()
    code_sha: str | None = None


def _run_tests(code_root: Path, venv: Path) -> None:
    tests = code_root / "tests" / "unit"
    if not tests.is_dir():
        raise SubmitError(
            f"{tests} missing; unit tests are required (or --no-tests)"
        )
    env = {**os.environ, "PYTHONPATH": f"{code_root / 'src'}:{code_root}"}
    proc = subprocess.run(
        [
            str(venv / "bin" / "python"),
            "-m",
            "pytest",
            "-q",
            "-x",
            "-m",
            "not gpu and not slow",
            str(tests),
        ],
        cwd=code_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SubmitError(
            "unit tests failed at this SHA:\n" + proc.stdout[-3000:]
        )


def _check_after(bus: Bus, run_set_id: str, after: Sequence[After]) -> None:
    """Refuse a chain that names an unqueued run-set or closes a cycle."""
    for a in after:
        if not QueueStore(bus.queue_dir(a.run_set)).jobkeys():
            raise SubmitError(f"--after {a.run_set}: no such run-set queued")
    seen: set[str] = set()
    todo = [a.run_set for a in after]
    while todo:
        rs = todo.pop()
        if rs == run_set_id:
            raise SubmitError(
                f"--after: {run_set_id} would wait for itself (cycle)"
            )
        if rs not in seen:
            seen.add(rs)
            upstream = QueueStore(bus.queue_dir(rs)).meta().after
            todo.extend(a.run_set for a in upstream)


def submit(opts: SubmitOptions) -> dict[str, object]:
    """Validate and enqueue a run-set; return a summary."""
    spec_path = opts.spec.resolve()
    repo = Path(git(spec_path.parent, "rev-parse", "--show-toplevel"))
    spec = parse_spec(yaml.safe_load(spec_path.read_text()))
    try:
        repo_rel = to_home_rel(repo)
    except ValueError as err:
        raise SubmitError(str(err)) from err
    paths = LabPaths.current()
    bus = Bus(paths.bus)
    if bus.archive_dir(spec.run_set_id).exists():
        raise SubmitError(
            f"{spec.run_set_id} is archived; submit under a new run_set_id"
        )
    _check_after(bus, spec.run_set_id, opts.after)

    if opts.code_sha is None:
        sha, dirty = resolve_sha(repo), is_dirty(repo)
    elif opts.dev:
        raise SubmitError("--code-sha pins a commit; it cannot run with --dev")
    else:
        try:
            sha = resolve_sha(repo, opts.code_sha)
        except PinError as err:
            raise SubmitError(f"--code-sha {opts.code_sha}: {err}") from err
        dirty = False
    runs = paths.labdata / spec.project / spec.tree / spec.run_set_id
    spec_sha = sha256_file(spec_path)
    early = read_json_or_none(runs / "run_set.json")
    if early is not None and (
        early.get("code_sha") != sha or early.get("spec_sha256") != spec_sha
    ):
        # cheap refusal before pinning/testing (full check below)
        check_staleness(
            early, {**early, "code_sha": sha, "spec_sha256": spec_sha}
        )
    if opts.dev:
        code_root, dsha = repo, (diff_sha256(repo) if dirty else None)
    else:
        if dirty:
            raise SubmitError(
                "tracked changes are uncommitted; commit or use --dev"
            )
        if has_remote(repo) and not is_pushed(repo, sha):
            raise SubmitError(f"{sha[:12]} is not pushed to origin; push first")
        code_root, dsha = ensure_pin(repo, sha), None
    lock = lock_sha256(code_root)
    venv = ensure_venv(
        code_root, venv_dir(paths.venvs, spec.project, lock, pathns()), lock
    )
    if not opts.no_tests:
        _run_tests(code_root, venv)

    now = bus.server_now()
    card = run_set_card(
        spec.run_set_id,
        spec.project,
        sha,
        lock,
        spec_sha,
        dirty and opts.dev,
        dsha,
        now,
    )
    card["smoke"] = spec.smoke
    card_path = runs / "run_set.json"
    stored = read_json_or_none(card_path)
    card["repo"] = repo_rel
    if stored is not None:
        check_staleness(stored, card)
        card = stored
    plans = plan_jobs(
        spec, to_home_rel(code_root), sha, lock, to_home_rel(runs)
    )
    summary = {
        "run_set_id": spec.run_set_id,
        "code_sha": sha,
        "dev": opts.dev,
        "pin": to_home_rel(code_root),
        "uv_lock_sha256": lock,
        "jobs": len(plans),
        "stages": {
            s.name: sum(p.job.stage == s.name for p in plans)
            for s in spec.stages
        },
    }
    if opts.after:
        summary["after"] = [a.text for a in opts.after]
    if opts.dry_run:
        return {**summary, "dry_run": True}

    store = QueueStore(bus.queue_dir(spec.run_set_id))
    meta = RunSetMeta(
        submitted_at=now,
        priority=spec.priority,
        max_running=spec.max_running,
        stage_max_running={
            s.name: s.max_running for s in spec.stages if s.max_running
        },
        after=opts.after,
    )
    recorded = store.record_meta(meta)
    if recorded != replace(
        meta,
        submitted_at=recorded.submitted_at,
        after=opts.after or recorded.after,
    ):
        raise SubmitError(
            "priority, max_running or --after differ from "
            f"{store.root / 'meta.json'}, which the first submit wrote; "
            "change a queued run-set with `lab priority` and `lab limit`"
        )
    added = 0
    for p in plans:
        cell_yaml = expand_home(p.cell_relpath) / "cell.yaml"
        text = yaml.safe_dump(dict(p.cell_config), sort_keys=True)
        try:
            create_only_text(cell_yaml, text, mode=0o644)
        except FileExistsError:
            if cell_yaml.read_text() != text:
                raise SubmitError(
                    f"{cell_yaml} exists with different content"
                ) from None
        added += store.add_job(p.job)
    store.unmark_done()
    card = dict(card)
    card["launches"] = [
        *card.get("launches", []),
        {
            "at": now,
            "spec_sha256": spec_sha,
            "jobs_added": added,
            "dev": opts.dev,
        },
    ]
    runs.mkdir(parents=True, exist_ok=True)
    if not (runs / "spec.yaml").exists():
        create_only_text(runs / "spec.yaml", spec_path.read_text(), 0o644)
    atomic_write_json(card_path, card, mode=0o644)
    return {**summary, "jobs_added": added, "card": str(card_path)}


def reconcile(
    run_set_id: str, project: str, new_ref: str, reason: str, dry_run: bool
) -> dict[str, object]:
    """Audited re-pin of a run-set's jobs that have not started yet.

    Creates the new pin + venv, then writes `<queue>/repin.json`; runners use
    it for every attempt that starts afterwards. Finished cells are never
    re-run. The advance is appended to the card's `sha_advances`.
    """
    paths = LabPaths.current()
    bus = Bus(paths.bus)
    cards = [
        paths.labdata / project / tree / run_set_id / "run_set.json"
        for tree in ("runs", "smoke")
    ]
    card_path = next((p for p in cards if p.exists()), cards[0])
    card = read_json(card_path)
    repo = expand_home(card["repo"])
    new_sha = resolve_sha(repo, new_ref)
    if has_remote(repo) and not is_pushed(repo, new_sha):
        raise SubmitError(f"{new_sha[:12]} is not pushed to origin")
    out: dict[str, object] = {
        "run_set_id": run_set_id,
        "from": card["code_sha"],
        "to": new_sha,
    }
    if dry_run:
        return {**out, "dry_run": True}
    pin = ensure_pin(repo, new_sha)
    lock = lock_sha256(pin)
    ensure_venv(pin, venv_dir(paths.venvs, project, lock, pathns()), lock)
    now = bus.server_now()
    atomic_write_json(
        bus.queue_dir(run_set_id) / "repin.json",
        {
            "code_sha": new_sha,
            "pin": to_home_rel(pin),
            "uv_lock_sha256": lock,
            "at": now,
        },
        mode=0o644,
    )
    card["sha_advances"] = [
        *card.get("sha_advances", []),
        {
            "from": card["code_sha"],
            "to": new_sha,
            "reason": reason,
            "at": now,
        },
    ]
    card["code_sha"], card["uv_lock_sha256"] = new_sha, lock
    atomic_write_json(card_path, card, mode=0o644)
    return out

"""GPU leases of one node: holds, pending holds, holders and handoff."""

from __future__ import annotations

import os
import signal
import sys
import time
import uuid
from collections.abc import Collection, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from labkit.daemon.node import Node
from labkit.domain.allocate import Packing, allocate
from labkit.domain.events import EventKind
from labkit.domain.fleet import GpuSample, GpuState
from labkit.domain.hold_wants import (
    grants,
    new_want,
    qualifying_gpus,
    want_expired,
    want_from_json,
    want_lease,
)
from labkit.domain.jobs import Job
from labkit.domain.leases import (
    Lease,
    LeaseState,
    begin_handoff,
    end_job,
    hold_expired,
    new_hold,
    start_job,
    start_packed_job,
)
from labkit.domain.schedule import (
    HoldRequestError,
    hold_spec,
    holds_to_release,
    packing_view,
)
from labkit.io.atomic_io import read_json_or_none
from labkit.io.bus_io import HOLD_WANTS_FILE
from labkit.io.proc_io import (
    is_alive,
    owned_by_me,
    signal_group,
    spawn_detached,
    starttime,
)
from labkit.io.smi_io import SmiError, sample_gpus

HANDOFF_WAIT_S = 60.0


def _alive(lease: Lease) -> bool:
    return is_alive(lease.pid, lease.start, lease.boot_id)


class Holds:
    """This node's GPU leases and the holder processes behind its holds.

    Attributes:
        leases: This user's lease per GPU index: a hold, a handoff or a job
            that has its GPUs to itself.
        packed: This user's packed JOB leases per GPU index; a GPU is never
            in both maps.
        wants: Open pending hold requests, oldest first.
        qualified: GPUs that qualified for each open request, by hold id,
            on the last pass.
    """

    def __init__(
        self,
        node: Node,
        leases: dict[int, Lease],
        packed: dict[int, list[Lease]] | None = None,
    ) -> None:
        self.node = node
        self.leases = leases
        self.packed = packed if packed is not None else {}
        raw = read_json_or_none(node.ndir / HOLD_WANTS_FILE) or {}
        self.wants = [want_from_json(d) for d in raw.get("wants", [])]
        self.qualified: dict[str, frozenset[int]] = {}

    def spawn_holder(self, lease: Lease, ttl_s: float) -> Lease:
        """Start the holder process for a HELD lease."""
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(lease.gpu),
            "LAB_HOLD_ID": str(lease.hold_id),
        }
        log = self.node.ndir / "holders" / f"gpu{lease.gpu}.{lease.hold_id}.log"
        pid = spawn_detached(
            [
                sys.executable,
                "-m",
                "labkit.daemon.holder",
                "--gpu",
                str(lease.gpu),
                "--mem-gb",
                str(lease.mem_gb),
                "--ttl-s",
                str(int(ttl_s)),
                "--reserve-gb",
                str(lease.reserve_gb),
                "--label",
                str(lease.label),
                "--shm",
                str(self.node.paths.shm),
            ],
            env,
            Path.home(),
            log,
        )
        return replace(
            lease, pid=pid, start=starttime(pid), boot_id=self.node.boot
        )

    def packing(self, now: float) -> Packing:
        """The allocator's view of the packed jobs at NFS server time `now`."""
        return packing_view(
            self.packed, now, self.node.fleet.defaults.pack_warmup_s
        )

    def gpus_used(self) -> int:
        """GPUs this user's holds and jobs use on the node."""
        return len(self.leases) + len(self.packed)

    def reconcile(self, now: float) -> None:
        """Expire holds, end finished jobs (rehold if asked), drop dead ones."""
        for g, jobs in list(self.packed.items()):
            alive = [lz for lz in jobs if _alive(lz)]
            if alive:
                self.packed[g] = alive
            else:
                del self.packed[g]
        for g, lz in list(self.leases.items()):
            if lz.state is LeaseState.HELD:
                if hold_expired(lz, now):
                    if lz.pid:
                        signal_group(lz.pid, signal.SIGTERM)
                    del self.leases[g]
                    self.node.emit(
                        EventKind.HOLD_EXPIRED,
                        "INFO",
                        "hold expired",
                        gpu=g,
                        hold=lz.hold_id,
                    )
                elif not _alive(lz):
                    del self.leases[g]
                    self.node.emit(
                        EventKind.HOLDER_DIED,
                        "WARN",
                        "holder died",
                        gpu=g,
                        hold=lz.hold_id,
                    )
            elif lz.state is LeaseState.JOB:
                if not _alive(lz):
                    nxt = end_job(lz, now)
                    if nxt is None:
                        del self.leases[g]
                    else:
                        self.leases[g] = self.spawn_holder(
                            nxt, (nxt.expires_at or now) - now
                        )
                        self.node.emit(
                            EventKind.HOLD_RESTORED,
                            run_set=lz.run_set_id,
                            job=lz.jobkey,
                            gpu=g,
                            hold=lz.hold_id,
                        )
            else:  # HANDOFF left over from a crash mid-pass
                del self.leases[g]

    def hold(
        self,
        body: dict[str, Any],
        states: dict[int, GpuState],
        samples: dict[int, GpuSample],
        now: float,
    ) -> dict[str, Any]:
        """Serve a hold request; GPUs it takes become MINE in `states`.

        A request with `pending_h` takes none now: it stays open and
        `fill_wants` serves it.
        """
        d = self.node.fleet.defaults
        hold_id = uuid.uuid4().hex[:8]
        if body.get("pending_h") is not None:
            return self._open_want(body, hold_id, now)
        try:
            spec = hold_spec(body, d)
        except HoldRequestError as err:
            return {"ok": False, "error": str(err)}
        alloc = allocate(
            self.node.policy,
            states,
            self.leases,
            spec.request,
            samples,
            self.packing(now),
        )
        if not alloc.ok:
            return {"ok": False, "error": alloc.reason}
        pids = self._start_holds(
            [
                new_hold(
                    g,
                    hold_id,
                    body.get("label", ""),
                    spec.mem_gb,
                    now + spec.ttl_h * 3600,
                    reserve_gb=spec.reserve_gb,  # other users may arrive later
                    shared=g in alloc.shared,
                )
                for g in alloc.gpus
            ],
            spec.ttl_h,
            states,
        )
        return {
            "ok": True,
            "gpus": list(alloc.gpus),
            "shared": list(alloc.shared),
            "hold_id": hold_id,
            "pids": pids,
        }

    def _start_holds(
        self, held: Sequence[Lease], ttl_h: float, states: dict[int, GpuState]
    ) -> dict[int, int | None]:
        """Start the holders of new HELD leases of one hold.

        Returns:
            The holder PID per GPU.
        """
        for lz in held:
            self.leases[lz.gpu] = self.spawn_holder(lz, ttl_h * 3600)
            states[lz.gpu] = GpuState.MINE
        self.node.emit(
            EventKind.HOLD_STARTED,
            "INFO",
            "hold started",
            gpus=[lz.gpu for lz in held],
            shared=[lz.gpu for lz in held if lz.shared],
            hold=held[0].hold_id,
            label=held[0].label,
            ttl_h=ttl_h,
        )
        return {lz.gpu: self.leases[lz.gpu].pid for lz in held}

    def _open_want(
        self, body: dict[str, Any], hold_id: str, now: float
    ) -> dict[str, Any]:
        try:
            want = new_want(
                body, self.node.fleet.defaults, self.node.policy, hold_id, now
            )
        except HoldRequestError as err:
            return {"ok": False, "error": str(err)}
        self.wants.append(want)
        self._save_wants()
        self.node.emit(
            EventKind.HOLD_PENDING,
            hold=hold_id,
            label=want.label,
            node=self.node.host,
            wanted=want.remaining,
            criteria=want.criteria,
            deadline=want.deadline,
        )
        return {
            "ok": True,
            "pending": True,
            "hold_id": hold_id,
            "deadline": want.deadline,
        }

    def _save_wants(self) -> None:
        self.node.save(
            HOLD_WANTS_FILE,
            {
                "host": self.node.host,
                "t": time.time(),
                "wants": [asdict(w) for w in self.wants],
            },
        )

    def fill_wants(
        self,
        states: dict[int, GpuState],
        samples: dict[int, GpuSample],
        now: float,
        reserved: Collection[int] = (),
    ) -> None:
        """Serve the open requests; GPUs they take become MINE in `states`.

        A request gets a GPU that qualified on this pass and on the last
        one, and closes when it has all it wants or is past its deadline.

        Args:
            states: Current classification per GPU index.
            samples: Latest reading per GPU index.
            now: NFS server time.
            reserved: GPUs kept for a waiting job; never held.
        """
        before, self.qualified = self.qualified, {}
        still_open = []
        for want in self.wants:
            what = {"hold": want.hold_id, "label": want.label}
            if want_expired(want, now):
                self.node.emit(
                    EventKind.HOLD_PENDING_EXPIRED,
                    **what,
                    remaining=want.remaining,
                )
                continue
            qualifying = qualifying_gpus(
                want,
                self.node.policy,
                states,
                self.leases,
                samples,
                reserved,
                self.packing(now),
            )
            granted = grants(
                want,
                qualifying,
                before.get(want.hold_id, ()),
                self.node.policy,
                self.gpus_used(),
            )
            if granted:
                self._start_holds(
                    [want_lease(want, g, qualifying[g], now) for g in granted],
                    want.ttl_h,
                    states,
                )
                for g in granted:
                    self.node.emit(
                        EventKind.HOLD_GRANTED,
                        gpu=g,
                        **what,
                        waited_s=round(now - want.created_at),
                        shared=qualifying[g],
                    )
                want = replace(want, granted=(*want.granted, *granted))
            if want.remaining:
                still_open.append(want)
                self.qualified[want.hold_id] = frozenset(qualifying) - set(
                    granted
                )
        if still_open != self.wants:
            self.wants = still_open
            self._save_wants()

    def release(self, body: dict[str, Any]) -> dict[str, Any]:
        """Serve a release request: stop the matching holders.

        It also cancels the open requests it covers: the one of
        `hold_id`, or all of them when it names no hold.
        """
        hold_id = body.get("hold_id")
        released = holds_to_release(self.leases, body.get("gpus"), hold_id)
        holds = [self.leases[g].hold_id for g in released]
        for g in released:
            pid = self.leases[g].pid
            if pid:
                signal_group(pid, signal.SIGTERM)
            del self.leases[g]
        if released:
            self.node.emit(EventKind.HOLD_RELEASED, gpus=released, holds=holds)
        out: dict[str, Any] = {"ok": True, "released": released}
        cancelled = [
            w for w in self.wants if not hold_id or w.hold_id == hold_id
        ]
        if cancelled:
            self.wants = [w for w in self.wants if w not in cancelled]
            self._save_wants()
            out["cancelled"] = [w.hold_id for w in cancelled]
        for want in cancelled:
            self.node.emit(
                EventKind.HOLD_PENDING_CANCELLED,
                hold=want.hold_id,
                label=want.label,
                remaining=want.remaining,
            )
        return out

    def handoff(self, gpus: tuple[int, ...], job: Job) -> bool:
        """Take held GPUs from their holders for `job`.

        Returns:
            False if a process of this user is still on them after
            HANDOFF_WAIT_S; the leases then stay in HANDOFF.
        """
        held = [self.leases[g] for g in gpus]
        for lz in held:
            self.leases[lz.gpu] = begin_handoff(
                lz, job.jobkey, job.requirements.rehold
            )
            if lz.pid:
                signal_group(lz.pid, signal.SIGTERM)
        what = {
            "run_set": job.run_set_id,
            "job": job.jobkey,
            "gpus": list(gpus),
        }
        self.node.emit(
            EventKind.HANDOFF_STARTED,
            **what,
            holds=[lz.hold_id for lz in held],
            pids=[lz.pid for lz in held],
        )
        t0 = time.monotonic()
        if not self._wait_released(gpus):
            return False
        self.node.emit(
            EventKind.HANDOFF_DONE,
            **what,
            waited_s=round(time.monotonic() - t0, 1),
        )
        return True

    def record_job(
        self,
        gpus: list[int],
        job: Job,
        pid: int,
        start: int | None,
        packed_at: float | None = None,
    ) -> None:
        """Lease `gpus` to the runner `pid` of `job`.

        Args:
            gpus: The job's GPUs.
            job: The job.
            pid: Its runner.
            start: Start time of `pid`.
            packed_at: NFS server time of the start of a job that runs
                packed; None for a job that has its GPUs to itself.
        """
        if packed_at is not None:
            for g in gpus:
                self.packed.setdefault(g, []).append(
                    start_packed_job(
                        g,
                        job.jobkey,
                        pid,
                        start,
                        self.node.boot,
                        job.run_set_id,
                        job.requirements.gpu_mem_gb,
                        packed_at,
                    )
                )
            return
        for g in gpus:
            self.leases[g] = start_job(
                self.leases.get(g),
                g,
                job.jobkey,
                pid,
                start,
                self.node.boot,
                job.run_set_id,
                job.requirements.borrow,
            )

    def _wait_released(self, gpus: tuple[int, ...]) -> bool:
        """Wait until none of this user's processes is left on `gpus`.

        Other users' processes on a shared GPU stay and are not waited for.
        """
        deadline = time.monotonic() + HANDOFF_WAIT_S
        while time.monotonic() < deadline:
            try:
                samples = sample_gpus()
            except SmiError:
                samples = None
            if samples is not None and not any(
                owned_by_me(p)
                for s in samples
                if s.index in gpus
                for p in s.pids
            ):
                return True
            time.sleep(2.0)
        return False

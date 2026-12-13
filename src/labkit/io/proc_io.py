"""Process identity, detached spawning and signalling of *own* processes."""

from __future__ import annotations

import ctypes
import itertools
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from labkit.io.atomic_io import open_append
from labkit.io.env_io import boot_id


def stat_fields(stat: str) -> list[str]:
    """Fields of a /proc/<pid>/stat line after `(comm)`, state first.

    `comm` may itself contain spaces and parentheses.
    """
    return stat.rsplit(")", 1)[1].split()


def _proc_stat(pid: int) -> list[str] | None:
    try:
        return stat_fields(Path(f"/proc/{pid}/stat").read_text())
    except (OSError, IndexError):
        return None


def starttime(pid: int) -> int | None:
    """Process start time in clock ticks since boot (field 22), or None."""
    f = _proc_stat(pid)
    return None if f is None else int(f[19])


def is_alive(pid: int | None, start: int | None, boot: str | None) -> bool:
    """True if the recorded process (pid + start time + boot) still runs."""
    if pid is None or boot != boot_id():
        return False
    f = _proc_stat(pid)
    if f is None or (start is not None and int(f[19]) != start):
        return False
    return f[0] != "Z"


def owned_by_me(pid: int) -> bool:
    """True if `pid` belongs to the current user."""
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except FileNotFoundError:
        return False


def module_args(pid: int, module: str) -> list[str] | None:
    """Arguments after `-m <module>` of this user's process `pid`, else None."""
    if not owned_by_me(pid):
        return None
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    argv = cmdline.decode(errors="replace").removesuffix("\0").split("\0")
    for i, pair in enumerate(itertools.pairwise(argv)):
        if pair == ("-m", module):
            return argv[i + 2 :]
    return None


def runs_module(pid: int, module: str) -> bool:
    """True if `pid` is this user's `python -m <module>` process."""
    return module_args(pid, module) is not None


def other_pids_running(module: str) -> list[int]:
    """PIDs of this user's other `python -m <module>` processes here."""
    return [
        int(d.name)
        for d in Path("/proc").iterdir()
        if d.name.isdigit()
        and int(d.name) != os.getpid()
        and runs_module(int(d.name), module)
    ]


def spawn_detached(
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    log: Path,
) -> int:
    """Start `argv` in a new session (survives labd restarts); return PID."""
    with open_append(log, "ab") as fh:
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return proc.pid


PR_SET_PDEATHSIG = 1


def parent_death_preexec() -> Callable[[], None] | None:
    """A `preexec_fn` that sends the child SIGTERM when its parent exits.

    Linux only (`prctl(PR_SET_PDEATHSIG)`); None elsewhere. The setting
    survives `exec` of a program that is not set-user-ID. A parent that
    already exited before the child set it is caught by comparing the
    parent PID.
    """
    if not sys.platform.startswith("linux"):
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    parent = os.getpid()

    def preexec() -> None:
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGTERM)

    return preexec


def signal_process(pid: int, sig: int) -> bool:
    """Signal `pid` alone if it is ours; False otherwise."""
    if not owned_by_me(pid):
        return False
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False


def signal_group(pid: int, sig: int = signal.SIGTERM) -> bool:
    """Signal the process group led by `pid` if it is ours; False otherwise."""
    if not owned_by_me(pid):
        return False
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        return False


def descendants(ppid_of: Mapping[int, int], root: int) -> list[int]:
    """`root` and every process below it, given a pid -> parent-pid map."""
    children: dict[int, list[int]] = {}
    for pid, ppid in ppid_of.items():
        children.setdefault(ppid, []).append(pid)
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(sorted(children.get(pid, [])))
    return out


def kill_tree(pid: int) -> list[str]:
    """SIGKILL `pid` and its descendants that are mine; return `pid:state`.

    The tree is read from /proc before any kill, so children that a dying
    parent would orphan are still found. Other users' processes are never
    signalled.
    """
    ppid_of = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and (f := _proc_stat(int(d.name))):
            ppid_of[int(d.name)] = int(f[1])
    killed = []
    for p in descendants(ppid_of, pid):
        f = _proc_stat(p)
        if f is None or not owned_by_me(p):
            continue
        try:
            os.kill(p, signal.SIGKILL)
            killed.append(f"{p}:{f[0]}")
        except ProcessLookupError:
            pass
    return killed

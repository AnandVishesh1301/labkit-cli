"""Install the launcher link and cron entries of this node; run labd."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from labkit.io.atomic_io import read_json_or_none
from labkit.io.bus_io import Bus
from labkit.io.env_io import LabPaths, labkit_root
from labkit.io.proc_io import runs_module, spawn_detached

CRON_TAG = "# labkit-labd"
LABD_MODULE = "labkit.daemon.labd"


class LauncherError(RuntimeError):
    """Raised when `~/.local/bin/lab` is a file labkit did not install."""


def link_launcher(home: Path, root: Path) -> Path:
    """Make `<home>/.local/bin/lab` a symlink to `bin/lab` of the checkout.

    The link is relative when the checkout is under `home`, because nodes
    may mount the shared home at different paths. A symlink at that path
    is replaced when it leads to `bin/lab` of a labkit checkout or to
    nothing (a moved checkout).

    Args:
        home: The home directory.
        root: The labkit checkout.

    Returns:
        The link.

    Raises:
        LauncherError: The path holds any other file or symlink.
    """
    home, root = home.resolve(), root.resolve()
    link = home / ".local" / "bin" / "lab"
    target = root / "bin" / "lab"
    if root.is_relative_to(home):
        target = Path(os.path.relpath(target, link.parent))
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return link
        if link.exists() and not _is_launcher(link.resolve()):
            raise LauncherError(
                f"{link} leads to {link.resolve()}, not a labkit launcher; "
                "move it away and run `lab bootstrap-local` again"
            )
    elif link.exists():
        raise LauncherError(
            f"{link} exists and is not a labkit launcher; move it away "
            "and run `lab bootstrap-local` again"
        )
    link.parent.mkdir(parents=True, exist_ok=True)
    new = link.with_name(f".lab.{os.getpid()}")
    new.symlink_to(target)
    os.replace(new, link)
    return link


def _is_launcher(path: Path) -> bool:
    return (
        path.name == "lab"
        and (path.parent.parent / "src" / "labkit" / "cli" / "lab.py").is_file()
    )


def cron_line() -> str:
    """The crontab entry that starts labd every 5 minutes if it is down."""
    lab = labkit_root() / "bin" / "lab"
    home = Path.home().resolve()
    if lab.is_relative_to(home):
        lab = Path("$HOME") / lab.relative_to(home)
    named = os.environ.get("LAB_ENV")
    env = f'LAB_ENV="{named}" ' if named else ""
    return f'*/5 * * * * {env}"{lab}" daemon >/dev/null 2>&1 {CRON_TAG}'


def crontab_with_labd(current: str) -> str:
    """Return crontab text `current` with labd's entries replaced."""
    lines = [ln for ln in current.splitlines() if CRON_TAG not in ln]
    reboot = cron_line().replace("*/5 * * * *", "@reboot", 1)
    return "\n".join([*lines, cron_line(), reboot]) + "\n"


def install_cron(paths: LabPaths) -> None:
    """Install labd's crontab entries and create this node's lab dirs."""
    cur = subprocess.run(
        ["crontab", "-l"], capture_output=True, text=True, check=False
    )
    new = crontab_with_labd(cur.stdout if cur.returncode == 0 else "")
    subprocess.run(["crontab", "-"], input=new, text=True, check=True)
    for d in (paths.bus, paths.labdata, paths.shm):
        d.mkdir(parents=True, exist_ok=True)


def start_labd(paths: LabPaths, host: str) -> None:
    """Start labd detached; it exits by itself if one already runs."""
    paths.shm.mkdir(mode=0o700, parents=True, exist_ok=True)
    spawn_detached(
        [sys.executable, "-m", LABD_MODULE],
        dict(os.environ),
        Path.home(),
        Bus(paths.bus).node_dir(host) / "labd.stdout.log",
    )


def stop_labd(bus: Bus, host: str) -> tuple[int, bool]:
    """SIGTERM this node's labd, found by its heartbeat PID.

    Returns:
        The heartbeat PID (0 if none) and whether it was this user's labd
        and got the signal.
    """
    hb = read_json_or_none(bus.node_dir(host) / "heartbeat.json")
    pid = int((hb or {}).get("pid", 0))
    if not runs_module(pid, LABD_MODULE):
        return pid, False
    os.kill(pid, signal.SIGTERM)
    return pid, True

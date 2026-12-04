"""Node identity and resolved paths."""

from __future__ import annotations

import os
import pwd
import socket
from dataclasses import dataclass
from pathlib import Path

import yaml

from labkit.domain.fleet import Fleet, FleetConfigError, build_fleet


def labkit_root() -> Path:
    """The labkit checkout this code runs from."""
    return Path(__file__).resolve().parents[3]


def current_user() -> str:
    """Login name of the process owner (cron does not set `$USER`)."""
    return pwd.getpwuid(os.getuid()).pw_name


def fleet_file() -> Path:
    """The fleet file.

    `$LAB_CONFIG` if set, else `~/.config/lab/nodes.yaml` if it exists,
    else `config/nodes.yaml` of the checkout.
    """
    named = os.environ.get("LAB_CONFIG")
    if named:
        return Path(named)
    own = Path.home() / ".config" / "lab" / "nodes.yaml"
    return own if own.is_file() else labkit_root() / "config" / "nodes.yaml"


def load_fleet() -> Fleet:
    """Load and validate the fleet file.

    Raises:
        FleetConfigError: No fleet file, or an inconsistent one.
    """
    path = fleet_file()
    if not path.is_file():
        raise FleetConfigError(
            f"no fleet file at {path}; write one from "
            f"{labkit_root() / 'config' / 'nodes.example.yaml'}"
        )
    return build_fleet(yaml.safe_load(path.read_text()))


def hostname() -> str:
    """Short hostname (the fleet node name)."""
    return socket.gethostname().split(".")[0]


def pathns() -> str:
    """Path namespace of this node: the name of the home's parent directory.

    Environments hold absolute paths, so nodes that mount the shared home
    at different paths each need their own.
    """
    return Path.home().parent.name


def boot_id() -> str:
    """Kernel boot id (detects PID reuse across reboots)."""
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def expand_home(rel: str) -> Path:
    """Expand a `~`-relative path with this node's HOME."""
    return Path(os.path.expanduser(rel))


def to_home_rel(path: Path) -> str:
    """Express an absolute path under HOME as `~/...`."""
    p = path.resolve() if path.exists() else path
    home = Path.home()
    try:
        return "~/" + str(p.relative_to(home))
    except ValueError as err:
        raise ValueError(f"{path} is not under HOME ({home})") from err


@dataclass(frozen=True)
class LabPaths:
    """Resolved bus/data paths on this node."""

    bus: Path
    labdata: Path
    shm: Path
    venvs: Path

    @classmethod
    def current(cls) -> LabPaths:
        """Paths for this node from the environment (or defaults)."""
        home = Path.home()
        return cls(
            bus=Path(os.environ.get("LAB_BUS", home / ".lab")),
            labdata=home / "labdata",
            shm=Path(f"/dev/shm/{current_user()}-lab"),
            venvs=home / ".cache" / "lab" / "venvs",
        )


def local_root(fleet: Fleet, node: str) -> Path | None:
    """Node-local heavy-artifact root, or None if the node has none."""
    loc = fleet.node(node).local
    return Path(loc) if loc else None

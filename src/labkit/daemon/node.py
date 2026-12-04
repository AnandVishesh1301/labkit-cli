"""What the parts of one labd share about its node."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from labkit.domain.fleet import Fleet, NodePolicy
from labkit.io.atomic_io import atomic_write_json
from labkit.io.bus_io import Bus
from labkit.io.env_io import LabPaths


@dataclass
class Node:
    """The node one labd runs on.

    Attributes:
        fleet: The fleet registry; labd reloads it before every pass.
        policy: This node's entry in `fleet`.
        ndir: `<bus>/nodes/<host>/`, written only by this labd.
        boot: Kernel boot id of this labd.
        emit: `emit(kind, level="INFO", msg="", dedupe_s=0.0,
            dedupe_key=None, **fields)` appends an event to this node's log.
    """

    fleet: Fleet
    policy: NodePolicy
    host: str
    paths: LabPaths
    bus: Bus
    ndir: Path
    boot: str
    emit: Callable[..., None]

    def save(self, name: str, obj: Any) -> None:
        """Atomically write one of this node's state files."""
        atomic_write_json(self.ndir / name, obj, mode=0o644)

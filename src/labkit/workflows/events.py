"""`lab events`: every node's event log as one stream."""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from typing import Any

from labkit.domain.events import merge_events
from labkit.io.bus_io import Bus

FOLLOW_INTERVAL_S = 10.0


def merged_events(bus: Bus, follow: bool) -> Iterator[Mapping[str, Any]]:
    """Yield all nodes' events in time order.

    Args:
        bus: The bus to read.
        follow: After the events already there, keep polling for new ones
            every FOLLOW_INTERVAL_S (each poll's events in time order).
    """
    offsets: dict[str, int] = {}
    while True:
        new = []
        for host in bus.event_hosts():
            events, offsets[host] = bus.read_events(host, offsets.get(host, 0))
            new.append(events)
        yield from merge_events(new)
        if not follow:
            return
        time.sleep(FOLLOW_INTERVAL_S)

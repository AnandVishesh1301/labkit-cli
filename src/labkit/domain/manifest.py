"""Run-set card provenance and the staleness check.

A launch whose provenance differs from the stored card raises instead of
mixing into it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SCHEMA_VERSION = 1
INVARIANT_KEYS = ("project", "code_sha", "uv_lock_sha256", "spec_sha256")


class StaleRunSetError(RuntimeError):
    """Raised when a launch would mix into a run-set with other provenance."""


def run_set_card(
    run_set_id: str,
    project: str,
    code_sha: str,
    uv_lock_sha256: str,
    spec_sha256: str,
    dirty: bool,
    diff_sha256: str | None,
    created_at: float,
) -> dict[str, Any]:
    """Build the provenance card stored as run_set.json."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_set_id": run_set_id,
        "project": project,
        "code_sha": code_sha,
        "uv_lock_sha256": uv_lock_sha256,
        "spec_sha256": spec_sha256,
        "dirty": dirty,
        "diff_sha256": diff_sha256,
        "created_at": created_at,
        "launches": [],
        "sha_advances": [],
    }


def check_staleness(stored: Mapping[str, Any], new: Mapping[str, Any]) -> None:
    """Refuse to add a launch whose invariants differ from the stored card."""
    diffs = [k for k in INVARIANT_KEYS if stored.get(k) != new.get(k)]
    if diffs:
        raise StaleRunSetError(
            f"run-set {stored.get('run_set_id')} differs in {diffs}; use a new "
            "run_set_id or `lab reconcile --new-sha` (audited)"
        )

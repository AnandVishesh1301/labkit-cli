"""Run-set spec -> cells -> jobs.

A run-set (campaign) is one YAML spec in the project repo. Each stage is a
grid of cells; each cell becomes one job running `python -m <module> --cell
<cell.yaml>` from the code pin. `after:` makes every job of a stage depend on
every job of the named stages (a barrier). A spec with `smoke: true` is a
throwaway check: its outputs go to the project's `smoke/` tree instead of
`runs/`, and its id must name it a smoke. Paths are stored `~`-relative and
`{python}` is resolved per node by the runner (nodes may mount the home at
different paths).
`priority` and `max_running` (of the run-set or of a stage) change when jobs
start, never the jobs themselves. `time_limit_h` and `stall_after_min` of a
stage bound and watch every attempt of its jobs.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from labkit.domain.jobs import Job, Requirements

RUN_SET_ID_RE = re.compile(
    r"^\d{8}_[a-z0-9][a-z0-9-]*(?:_[a-z0-9][a-z0-9.-]*)*$"
)
PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SMOKE_ID_RE = re.compile(r"_smoke\d*(?:_|$)")
PYTHON_PLACEHOLDER = "{python}"


class RunSetSpecError(ValueError):
    """Raised for an invalid run-set spec."""


def validate_run_set_id(run_set_id: str) -> None:
    """Raise unless `run_set_id` is `{YYYYMMDD}_{purpose}[_{scale}...]`."""
    if not RUN_SET_ID_RE.match(run_set_id):
        raise RunSetSpecError(
            f"bad run_set_id {run_set_id!r}; want YYYYMMDD_purpose[_scale]"
        )


@dataclass(frozen=True)
class StageSpec:
    """One stage of a run-set.

    Attributes:
        time_limit_h: Hours after which an attempt of a job is ended.
        stall_after_min: Minutes without log output after which a running
            job is reported as stalled.
    """

    name: str
    module: str
    grid: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    params: Mapping[str, Any] = field(default_factory=dict)
    requirements: Requirements = field(default_factory=Requirements)
    after: tuple[str, ...] = ()
    max_running: int | None = None
    time_limit_h: float | None = None
    stall_after_min: float | None = None


@dataclass(frozen=True)
class RunSetSpec:
    """A whole run-set spec.

    Attributes:
        smoke: Throwaway check; outputs live under `smoke/`, not `runs/`.
        priority: Higher runs first among the queued run-sets.
        max_running: Most jobs running at once on all nodes (None = no
            cap); a stage's `max_running` caps that stage the same way.
    """

    run_set_id: str
    project: str
    stages: tuple[StageSpec, ...]
    max_attempts: int = 3
    smoke: bool = False
    priority: int = 0
    max_running: int | None = None

    @property
    def tree(self) -> str:
        """Output tree under `<labdata or local>/<project>/`."""
        return "smoke" if self.smoke else "runs"


def _max_running(raw: Mapping[str, Any], where: str) -> int | None:
    cap = raw.get("max_running")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise RunSetSpecError(
            f"{where}: max_running must be a positive integer, got {cap!r}"
        )
    return cap


def _positive(raw: Mapping[str, Any], key: str, where: str) -> float | None:
    value = raw.get(key)
    if value is None:
        return None
    if type(value) not in (int, float) or value <= 0:
        raise RunSetSpecError(
            f"{where}: {key} must be a positive number, got {value!r}"
        )
    return float(value)


def parse_spec(raw: Mapping[str, Any]) -> RunSetSpec:
    """Validate and build a RunSetSpec from parsed YAML."""
    validate_run_set_id(raw["run_set_id"])
    if not PROJECT_RE.match(raw["project"]):
        raise RunSetSpecError(f"bad project name {raw['project']!r}")
    stages = []
    for s in raw["stages"]:
        req = dict(s.get("requirements", {}))
        for k in ("gpu_models", "nodes", "explicit_gpus"):
            if k in req:
                req[k] = tuple(req[k])
        try:
            name, module = s["name"], s["module"]
            requirements = Requirements(**req)
        except KeyError as err:
            raise RunSetSpecError(
                f"stage {s.get('name')}: missing {err}"
            ) from err
        except (TypeError, ValueError) as err:
            raise RunSetSpecError(f"stage {s['name']}: {err}") from err
        stages.append(
            StageSpec(
                name=name,
                module=module,
                grid=dict(s.get("grid", {})),
                params=dict(s.get("params", {})),
                requirements=requirements,
                after=tuple(s.get("after", ())),
                max_running=_max_running(s, f"stage {s['name']}"),
                time_limit_h=_positive(s, "time_limit_h", f"stage {s['name']}"),
                stall_after_min=_positive(
                    s, "stall_after_min", f"stage {s['name']}"
                ),
            )
        )
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise RunSetSpecError("duplicate stage names")
    for s in stages:
        if not re.match(r"^[a-z0-9][a-z0-9_-]*$", s.name):
            raise RunSetSpecError(f"bad stage name {s.name!r}")
        unknown = set(s.after) - set(names[: names.index(s.name)])
        if unknown:
            raise RunSetSpecError(
                f"stage {s.name}: `after` {sorted(unknown)} not earlier"
            )
    smoke = raw.get("smoke", False)
    if not isinstance(smoke, bool):
        raise RunSetSpecError(f"smoke must be true/false, got {smoke!r}")
    if smoke and not SMOKE_ID_RE.search(raw["run_set_id"]):
        raise RunSetSpecError(
            f"smoke run_set_id {raw['run_set_id']!r} must name it a smoke, "
            "e.g. YYYYMMDD_purpose_smoke1"
        )
    priority = raw.get("priority", 0)
    if type(priority) is not int:
        raise RunSetSpecError(f"priority must be an integer, got {priority!r}")
    return RunSetSpec(
        run_set_id=raw["run_set_id"],
        project=raw["project"],
        stages=tuple(stages),
        max_attempts=int(raw.get("max_attempts", 3)),
        smoke=smoke,
        priority=priority,
        max_running=_max_running(raw, "run-set"),
    )


def _slug(v: Any) -> str:
    s = re.sub(r"[^A-Za-z0-9.]+", "-", str(v)).strip("-")
    return s or "x"


def cell_id(point: Mapping[str, Any]) -> str:
    """Deterministic, path-safe id of one grid point ('all' if empty)."""
    if not point:
        return "all"
    return "_".join(f"{_slug(k)}-{_slug(point[k])}" for k in sorted(point))


def expand_cells(stage: StageSpec) -> list[dict[str, Any]]:
    """Cartesian product of the stage grid (keys sorted for determinism)."""
    keys = sorted(stage.grid)
    return [
        dict(zip(keys, values, strict=True))
        for values in itertools.product(*(stage.grid[k] for k in keys))
    ]


@dataclass(frozen=True)
class CellPlan:
    """One planned cell: its job plus the config written for it."""

    job: Job
    cell_config: Mapping[str, Any]
    cell_relpath: str


def plan_jobs(
    spec: RunSetSpec,
    pin_rel: str,
    code_sha: str,
    uv_lock_sha256: str,
    runs_rel: str,
) -> list[CellPlan]:
    """Expand a spec into cell plans.

    Args:
        spec: The run-set spec.
        pin_rel: `~`-relative path of the code pin (job cwd).
        code_sha: Git SHA of the pin.
        uv_lock_sha256: sha256 of the pin's uv.lock (selects the venv).
        runs_rel: `~`-relative light results root of this run-set.

    Returns:
        One CellPlan per cell, in stage order.

    Raises:
        RunSetSpecError: If two cells would share a cell dir.
    """
    plans: list[CellPlan] = []
    keys_by_stage: dict[str, list[str]] = {}
    for stage in spec.stages:
        deps = tuple(k for a in stage.after for k in keys_by_stage[a])
        keys_by_stage[stage.name] = []
        for point in expand_cells(stage):
            cid = cell_id(point)
            jobkey = f"{stage.name}.{cid}"
            rel = f"{runs_rel}/{stage.name}/{cid}"
            cell_yaml = f"{rel}/cell.yaml"
            env = {
                "LAB_PROJECT": spec.project,
                "LAB_RUN_SET_ID": spec.run_set_id,
                "LAB_STAGE": stage.name,
                "LAB_CELL_ID": cid,
                "LAB_CODE_PIN_SHA": code_sha,
                "LAB_UV_LOCK_SHA256": uv_lock_sha256,
                "LAB_PIN": pin_rel,
                "LAB_CELL_DIR_NFS": rel,
            }
            if spec.smoke:
                env["LAB_SMOKE"] = "1"
            job = Job(
                jobkey=jobkey,
                run_set_id=spec.run_set_id,
                stage=stage.name,
                argv=(
                    PYTHON_PLACEHOLDER,
                    "-m",
                    stage.module,
                    "--cell",
                    cell_yaml,
                ),
                cwd=pin_rel,
                env=env,
                requirements=stage.requirements,
                deps=deps,
                max_attempts=spec.max_attempts,
                time_limit_h=stage.time_limit_h,
                stall_after_min=stage.stall_after_min,
            )
            cfg = {
                "run_set_id": spec.run_set_id,
                "project": spec.project,
                "stage": stage.name,
                "cell_id": cid,
                "code_sha": code_sha,
                "grid": point,
                "params": {**stage.params, **point},
            }
            plans.append(CellPlan(job=job, cell_config=cfg, cell_relpath=rel))
            keys_by_stage[stage.name].append(jobkey)
    rels = [p.cell_relpath for p in plans]
    if len(set(rels)) != len(rels):
        raise RunSetSpecError("two cells map to the same cell dir")
    return plans

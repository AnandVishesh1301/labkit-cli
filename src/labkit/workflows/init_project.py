"""`lab init-project`: render templates/project into a dir (create-only)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from labkit.domain.runset import PROJECT_RE


class InitError(RuntimeError):
    """Raised when initialization would overwrite or is invalid."""


@dataclass
class InitReport:
    """Files created and skipped (already present, identical)."""

    created: list[str] = field(default_factory=list)
    identical: list[str] = field(default_factory=list)


def _render(text: str, subs: dict[str, str]) -> str:
    for k, v in subs.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def init_project(
    template: Path,
    target: Path,
    project: str,
    package: str | None = None,
) -> InitReport:
    """Render the template into `target`; never overwrite differing files.

    Raises:
        InitError: Bad names, or a file exists with different content.
    """
    if not PROJECT_RE.match(project):
        raise InitError(f"project must match {PROJECT_RE.pattern}: {project!r}")
    pkg = package or project.replace("-", "_")
    if not pkg.isidentifier():
        raise InitError(f"package {pkg!r} is not a Python identifier")
    subs = {"project": project, "package": pkg, "date": time.strftime("%Y%m%d")}
    plan: dict[Path, str] = {}
    for src in sorted(template.rglob("*")):
        if src.is_file() and "__pycache__" not in src.parts:
            rel = _render(str(src.relative_to(template)), subs)
            plan[target / rel] = _render(src.read_text(), subs)
    conflicts = [
        str(p) for p, t in plan.items() if p.exists() and p.read_text() != t
    ]
    if conflicts:
        raise InitError(
            "would overwrite existing files: " + ", ".join(conflicts)
        )
    rep = InitReport()
    for p, text in plan.items():
        rel = str(p.relative_to(target))
        if p.exists():
            rep.identical.append(rel)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        rep.created.append(rel)
    return rep

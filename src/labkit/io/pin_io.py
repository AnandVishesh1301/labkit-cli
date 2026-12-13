"""Code pins (one detached worktree per SHA, on NFS) and per-lock venvs.

A pin is created once on NFS and is valid on every node. Venvs are keyed by
(uv.lock sha256, path namespace) and synced with `--no-install-project`;
jobs import the pin via PYTHONPATH.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

from labkit.io.atomic_io import atomic_write_text, sha256_file, sha256_text

PIN_DIR = ".code_pins"
# Not ".locks": another tool may keep regular lock files there for the same
# pins, and a directory lock cannot share a path with a file lock.
PIN_LOCK_DIR = ".lab-locks"
OVERLAYS = ("configs/paths/local.yaml", ".env")
READY = ".lab_ready"


class PinError(RuntimeError):
    """Raised when a code pin or venv cannot be made safely."""


def git(repo: Path, *args: str, check: bool = True) -> str:
    """Run git in `repo` and return stdout (stripped)."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise PinError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def resolve_sha(repo: Path, ref: str = "HEAD") -> str:
    """Full commit SHA of `ref`."""
    return git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")


def is_dirty(repo: Path) -> bool:
    """True if tracked files have uncommitted changes."""
    return bool(git(repo, "status", "--porcelain", "--untracked-files=no"))


def diff_sha256(repo: Path) -> str:
    """sha256 of the working-tree diff against HEAD (dev launches)."""
    return sha256_text(git(repo, "diff", "HEAD"))


def has_remote(repo: Path) -> bool:
    """True if the repo has an `origin` remote."""
    return "origin" in git(repo, "remote").split()


def is_pushed(repo: Path, sha: str) -> bool:
    """True if `sha` is on some origin branch (after fetching)."""
    git(repo, "fetch", "--quiet", "origin")
    return bool(git(repo, "branch", "-r", "--contains", sha))


@contextlib.contextmanager
def nfs_lock(
    path: Path, stale_s: float = 1800.0, wait_s: float = 3600.0
) -> Iterator[None]:
    """Cross-node lock via atomic mkdir (flock is not used on NFS)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            if not path.is_dir():
                raise PinError(
                    f"lock {path} exists and is not a directory; another "
                    "tool uses this path"
                ) from None
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > stale_s:
                shutil.rmtree(path, ignore_errors=True)
                if path.exists():
                    raise PinError(f"cannot remove stale lock {path}") from None
                continue
            if time.monotonic() > deadline:
                raise PinError(f"timed out waiting for lock {path}") from None
            time.sleep(2.0)
    try:
        yield
    finally:
        shutil.rmtree(path, ignore_errors=True)


def ensure_pin(repo: Path, sha: str) -> Path:
    """Create (or verify) `<repo>/.code_pins/<sha>` as a detached worktree.

    Another tool may create the same pin at the same time; a pin
    that appeared while `git worktree add` failed is accepted if it is at
    `sha`.
    """
    pin = repo / PIN_DIR / sha
    with nfs_lock(repo / PIN_DIR / PIN_LOCK_DIR / f"{sha}.lock"):
        if not pin.exists():
            try:
                git(repo, "worktree", "add", "--detach", str(pin), sha)
            except PinError:
                if not pin.exists():
                    raise
        head = git(pin, "rev-parse", "HEAD")
        if head != sha:
            raise PinError(f"pin {pin} is at {head}, not {sha}")
        for rel in OVERLAYS:
            src, dst = repo / rel, pin / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
    return pin


def lock_sha256(pin: Path) -> str:
    """sha256 of the pin's uv.lock."""
    lock = pin / "uv.lock"
    if not lock.is_file():
        raise PinError(f"{pin} has no uv.lock (uv is required)")
    return sha256_file(lock)


def venv_dir(venvs_root: Path, project: str, lock_hash: str, ns: str) -> Path:
    """Venv path for (project, uv.lock hash, path namespace)."""
    return venvs_root / project / f"{lock_hash[:16]}-{ns}"


def venv_ready(venv: Path, lock_hash: str) -> bool:
    """True if `venv` was fully synced for `lock_hash`."""
    try:
        return (venv / READY).read_text().strip() == lock_hash
    except FileNotFoundError:
        return False


def ensure_venv(pin: Path, venv: Path, lock_hash: str) -> Path:
    """Sync `venv` from the pin's lock (once per lock+namespace)."""
    if venv_ready(venv, lock_hash):
        return venv
    with nfs_lock(venv.with_name(venv.name + ".lock")):
        if venv_ready(venv, lock_hash):
            return venv
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)}
        proc = subprocess.run(
            [
                "uv",
                "sync",
                "--frozen",
                "--no-install-project",
                "--project",
                str(pin),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise PinError(f"uv sync failed for {venv}: {proc.stderr[-2000:]}")
        atomic_write_text(venv / READY, lock_hash + "\n", mode=0o644)
    return venv

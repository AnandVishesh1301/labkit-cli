"""Atomic and create-only file writes, with retries on transient NFS errors.

On a soft NFS mount an operation can fail with EIO, ESTALE or ETIMEDOUT and
succeed a moment later, and a nearly full server answers some writes with
ENOSPC. The functions here retry those errors (`nfs_retry`). A read that
still fails raises, so callers treat the file as unknown, never as empty.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, ParamSpec, TypeVar

_P = ParamSpec("_P")
_T = TypeVar("_T")
_TRANSIENT = {
    errno.EIO,
    errno.ESTALE,
    errno.ETIMEDOUT,
    errno.EAGAIN,
    errno.ENOSPC,
}


def nfs_retry(
    attempts: int = 4, base_s: float = 0.5
) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """Retry a function on transient NFS errors with exponential backoff."""

    def deco(fn: Callable[_P, _T]) -> Callable[_P, _T]:
        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            for i in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except OSError as err:
                    if err.errno not in _TRANSIENT or i == attempts - 1:
                        raise
                    time.sleep(base_s * 2**i)
            raise AssertionError("unreachable")

        return wrapper

    return deco


@nfs_retry()
def open_append(path: Path, mode: str = "a") -> IO[Any]:
    """Open `path` for appending (`mode` "a" or "ab"); create its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open(mode)


@nfs_retry()
def atomic_write_text(path: Path, text: str, mode: int = 0o600) -> None:
    """Write `text` to `path` via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, obj: Any, mode: int = 0o600) -> None:
    """Atomically write `obj` as indented JSON."""
    atomic_write_text(
        path, json.dumps(obj, indent=2, sort_keys=True) + "\n", mode
    )


@nfs_retry()
def create_only_text(path: Path, text: str, mode: int = 0o600) -> None:
    """Create `path` with `text`; raise FileExistsError if it exists.

    Content is written to a temp file first and hard-linked into place, so a
    reader never sees a partial file and the create is atomic (O_EXCL-like).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        try:
            os.link(tmp, path)
        except FileExistsError:
            # NFS may answer a retransmitted, already-applied LINK with EEXIST.
            if os.stat(tmp).st_nlink != 2:
                raise
    finally:
        Path(tmp).unlink(missing_ok=True)


def create_only_json(path: Path, obj: Any, mode: int = 0o600) -> None:
    """Create `path` as JSON; raise FileExistsError if it exists."""
    create_only_text(
        path, json.dumps(obj, indent=2, sort_keys=True) + "\n", mode
    )


@nfs_retry()
def read_json(path: Path) -> Any:
    """Read JSON; FileNotFoundError propagates (absence is meaningful)."""
    return json.loads(path.read_text())


def read_json_or_none(path: Path) -> Any | None:
    """Read JSON, or None if the file does not exist."""
    try:
        return read_json(path)
    except FileNotFoundError:
        return None


@nfs_retry()
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Hex sha256 of a UTF-8 string."""
    return hashlib.sha256(text.encode()).hexdigest()

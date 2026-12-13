"""Non-blocking flock guard preventing overlapping OmniVault scan/timer/watcher runs."""
from __future__ import annotations

import errno
import fcntl
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class ScanLockError(RuntimeError):
    """Raised when another OmniVault process holds the scan lock."""


@contextmanager
def acquire_scan_lock(lock_path: Path, *, blocking: bool = False) -> Iterator[Path]:
    """Acquire an advisory kernel flock on `lock_path`, compatible with `/usr/bin/flock`."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = lock_path.open("a+")
    flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        try:
            fcntl.flock(fd.fileno(), flags)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise ScanLockError(f"Another OmniVault run holds lock {lock_path}") from exc
            raise
        yield lock_path
    finally:
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
        finally:
            fd.close()


"""Streaming SHA-256 hashing with SQLite incremental (path, size_bytes, mtime) caching."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from omnivault.db.repository import lookup_cached_sha256, upsert_hash_cache


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 digest in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_file_sha256(
    path: Path,
    *,
    conn: sqlite3.Connection | None = None,
    size_bytes: int | None = None,
    mtime: float | None = None,
    use_cache: bool = True,
) -> tuple[str, bool]:
    """Return (sha256, cache_hit), skipping file reads when (path, size, mtime) match SQLite."""
    if size_bytes is None or mtime is None:
        st = path.stat()
        size_bytes = st.st_size
        mtime = st.st_mtime

    if conn is not None and use_cache:
        cached = lookup_cached_sha256(conn, path, size_bytes, mtime)
        if cached is not None:
            return cached, True

    digest = sha256_file(path)
    if conn is not None and use_cache:
        upsert_hash_cache(conn, path, size_bytes, mtime, digest)
    return digest, False


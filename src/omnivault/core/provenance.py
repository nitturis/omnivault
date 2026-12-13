"""Provenance capture: xattr, Firefox places.sqlite fallback, and /proc/<pid>/cmdline."""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import quote

from omnivault.core.xattr_manager import read_provenance_xattrs, write_provenance_xattrs
from omnivault.db.repository import (
    get_provenance_for_file,
    get_provenance_for_path,
    upsert_provenance,
)


def read_proc_cmdline(pid: int) -> str | None:
    """Read invoking command line from `/proc/<pid>/cmdline` on Linux."""
    proc_file = Path(f"/proc/{pid}/cmdline")
    try:
        raw = proc_file.read_bytes()
    except OSError:
        return None
    parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
    return " ".join(parts) if parts else None


def default_firefox_places_paths() -> list[Path]:
    """Discover existing Firefox `places.sqlite` files in standard and snap profiles."""
    roots = [
        Path.home() / ".mozilla" / "firefox",
        Path.home() / "snap" / "firefox" / "common" / ".mozilla" / "firefox",
    ]
    found: list[Path] = []
    for root in roots:
        if root.exists() and root.is_dir():
            found.extend(sorted(root.glob("*/places.sqlite")))
    return found


def _open_places_readonly(places_db: Path) -> tuple[sqlite3.Connection, Path | None]:
    """Open Firefox places.sqlite read-only, copying to temp if Firefox holds an exclusive lock."""
    uri = f"file:{quote(str(places_db.resolve()))}?mode=ro&immutable=1"
    try:
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn, None
    except sqlite3.OperationalError:
        tmp = Path(tempfile.mkdtemp(prefix="ov_places_")) / "places.sqlite"
        shutil.copy2(places_db, tmp)
        conn = sqlite3.connect(f"file:{quote(str(tmp))}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn, tmp.parent


def query_firefox_places(
    file_path: Path, *, places_paths: list[Path] | None = None
) -> dict[str, str] | None:
    """Read-only lookup of download origin_url/tab_title from Firefox `places.sqlite`."""
    candidates = places_paths if places_paths is not None else default_firefox_places_paths()
    target_uri = file_path.resolve().as_uri()
    filename_pattern = f"%/{quote(file_path.name)}"

    for places_db in candidates:
        if not places_db.exists():
            continue
        conn = None
        tmp_dir: Path | None = None
        try:
            conn, tmp_dir = _open_places_readonly(places_db)
            row = conn.execute(
                "SELECT p.url AS origin_url, p.title AS tab_title "
                "FROM moz_annos a "
                "JOIN moz_anno_attributes attr ON attr.id = a.anno_attribute_id "
                "JOIN moz_places p ON p.id = a.place_id "
                "WHERE attr.name = 'downloads/destinationFileURI' "
                "AND (a.content = ? OR a.content LIKE ?) "
                "ORDER BY a.dateAdded DESC LIMIT 1",
                (target_uri, filename_pattern),
            ).fetchone()
            if row and row["origin_url"]:
                return {
                    "origin_url": str(row["origin_url"]),
                    "tab_title": str(row["tab_title"] or ""),
                    "source_app": "firefox_places",
                }
        except sqlite3.Error:
            continue
        finally:
            if conn is not None:
                conn.close()
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def capture_provenance(
    conn: sqlite3.Connection,
    path: Path,
    *,
    file_id: int | None = None,
    origin_url: str | None = None,
    referrer: str | None = None,
    tab_title: str | None = None,
    mime_type: str | None = None,
    file_size: int | None = None,
    source_app: str | None = None,
    cmdline: str | None = None,
    sha256: str | None = None,
    write_xattr: bool = True,
    places_paths: list[Path] | None = None,
) -> dict:
    """Merge explicit, xattr, SQLite, and Firefox places provenance and persist both DB + xattr."""
    existing_xattr = read_provenance_xattrs(path) if path.exists() else {}
    existing_db = (
        get_provenance_for_file(conn, file_id, path)
        if file_id is not None
        else get_provenance_for_path(conn, path)
    )

    merged_url = origin_url or existing_xattr.get("origin_url") or (existing_db["origin_url"] if existing_db else None)
    merged_ref = referrer or existing_xattr.get("referrer") or (existing_db["referrer"] if existing_db else None)
    merged_title = tab_title or existing_xattr.get("tab_title") or (existing_db["tab_title"] if existing_db else None)
    merged_app = source_app or existing_xattr.get("source_app") or (existing_db["source_app"] if existing_db else None)
    merged_cmd = cmdline or (existing_db["cmdline"] if existing_db else None)
    merged_sha = sha256 or existing_xattr.get("sha256")

    if not merged_url and path.exists():
        ff = query_firefox_places(path, places_paths=places_paths)
        if ff:
            merged_url = ff["origin_url"]
            merged_title = merged_title or ff.get("tab_title")
            merged_app = merged_app or ff.get("source_app")

    size_val = file_size
    if size_val is None and path.exists():
        try:
            size_val = path.stat().st_size
        except OSError:
            size_val = None

    prov_id = upsert_provenance(
        conn,
        target_path=path,
        file_id=file_id,
        origin_url=merged_url,
        referrer=merged_ref,
        tab_title=merged_title,
        mime_type=mime_type,
        file_size=size_val,
        source_app=merged_app,
        cmdline=merged_cmd,
    )
    conn.commit()

    xattr_results: dict[str, bool] = {}
    if write_xattr and path.exists():
        xattr_results = write_provenance_xattrs(
            path,
            sha256=merged_sha,
            origin_url=merged_url,
            referrer=merged_ref,
            tab_title=merged_title,
            source_app=merged_app,
            file_id=file_id,
        )

    return {
        "provenance_id": prov_id,
        "origin_url": merged_url,
        "referrer": merged_ref,
        "tab_title": merged_title,
        "source_app": merged_app,
        "cmdline": merged_cmd,
        "sha256": merged_sha,
        "xattr_written": any(xattr_results.values()),
        "xattr_fields": xattr_results,
    }


def backfill_vault_xattrs(conn: sqlite3.Connection, *, limit: int | None = None) -> dict[str, int]:
    """Mirror `sha256` and known `origin_url` provenance onto active files on disk."""
    sql = "SELECT id, current_path, sha256 FROM files WHERE status = 'active' ORDER BY id DESC"
    params: list[object] = []
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(sql, params).fetchall()

    stats = {"checked": 0, "updated": 0, "missing": 0, "unsupported": 0}
    for r in rows:
        p = Path(r["current_path"])
        if not p.exists():
            stats["missing"] += 1
            continue
        stats["checked"] += 1
        prov = get_provenance_for_file(conn, int(r["id"]), p)
        written = write_provenance_xattrs(
            p,
            sha256=r["sha256"],
            origin_url=prov["origin_url"] if prov else None,
            referrer=prov["referrer"] if prov else None,
            tab_title=prov["tab_title"] if prov else None,
            source_app=prov["source_app"] if prov else None,
            file_id=int(r["id"]),
        )
        if any(written.values()):
            stats["updated"] += 1
        elif written:
            stats["unsupported"] += 1
    return stats


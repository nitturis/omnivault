"""SQLite repository: schema setup, incremental hash cache, search, and reports."""
from __future__ import annotations

import array
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Sequence

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite in WAL mode and apply idempotent schema migrations."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_PATH.read_text())
    conn.commit()
    return conn


def lookup_cached_sha256(
    conn: sqlite3.Connection, path: Path, size_bytes: int, mtime: float
) -> str | None:
    """Return cached SHA-256 if (path, size_bytes, mtime) match SQLite."""
    p_str = str(path)
    row = conn.execute(
        "SELECT sha256, size_bytes, mtime FROM hash_cache WHERE path = ?",
        (p_str,),
    ).fetchone()
    if row and row["size_bytes"] == size_bytes and abs(row["mtime"] - mtime) < 1e-6:
        return row["sha256"]

    row = conn.execute(
        "SELECT sha256, size_bytes, mtime FROM files WHERE current_path = ? AND status = 'active'",
        (p_str,),
    ).fetchone()
    if row and row["size_bytes"] == size_bytes and abs(row["mtime"] - mtime) < 1e-6:
        return row["sha256"]
    return None


def upsert_hash_cache(
    conn: sqlite3.Connection, path: Path, size_bytes: int, mtime: float, sha256: str
) -> None:
    """Persist computed SHA-256 keyed by (path, size_bytes, mtime)."""
    conn.execute(
        "INSERT INTO hash_cache(path, size_bytes, mtime, sha256, cached_at) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(path) DO UPDATE SET "
        "size_bytes=excluded.size_bytes, mtime=excluded.mtime, "
        "sha256=excluded.sha256, cached_at=excluded.cached_at",
        (str(path), size_bytes, mtime, sha256, datetime.now().isoformat(timespec="seconds")),
    )


def record_event(
    conn: sqlite3.Connection,
    event_type: str,
    source: Path | None,
    dest: Path | None,
    digest: str | None,
    details: str = "",
) -> None:
    """Insert an audit lifecycle event."""
    conn.execute(
        "INSERT INTO events(event_time, event_type, source_path, destination_path, sha256, details) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            datetime.now().isoformat(timespec="seconds"),
            event_type,
            str(source) if source else None,
            str(dest) if dest else None,
            digest,
            details,
        ),
    )


def find_active_by_sha256(conn: sqlite3.Connection, digest: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, current_path FROM files WHERE sha256 = ? AND status = 'active'",
        (digest,),
    ).fetchall()


def upsert_active_file(
    conn: sqlite3.Connection,
    *,
    digest: str,
    original_path: Path,
    current_path: Path,
    size_bytes: int,
    mtime: float,
    mime_type: str | None,
    category: str,
    source_label: str,
    now: str,
) -> int:
    cursor = conn.execute(
        "INSERT INTO files(sha256, original_path, current_path, original_filename, "
        "size_bytes, mtime, mime_type, category, source_label, status, first_seen, last_seen) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?) "
        "ON CONFLICT(current_path) DO UPDATE SET "
        "sha256=excluded.sha256, size_bytes=excluded.size_bytes, mtime=excluded.mtime, "
        "mime_type=excluded.mime_type, category=excluded.category, status='active', "
        "last_seen=excluded.last_seen",
        (
            digest, str(original_path), str(current_path), original_path.name,
            size_bytes, mtime, mime_type, category, source_label, now, now,
        ),
    )
    return int(cursor.lastrowid)


def insert_quarantined_duplicate(
    conn: sqlite3.Connection,
    *,
    digest: str,
    original_path: Path,
    quarantine_path: Path,
    size_bytes: int,
    mtime: float,
    mime_type: str | None,
    category: str,
    source_label: str,
    duplicate_of: int | None,
    now: str,
) -> None:
    conn.execute(
        "INSERT INTO files(sha256, original_path, current_path, original_filename, "
        "size_bytes, mtime, mime_type, category, source_label, status, duplicate_of, "
        "first_seen, last_seen) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'duplicate_quarantined', ?, ?, ?)",
        (
            digest, str(original_path), str(quarantine_path), original_path.name,
            size_bytes, mtime, mime_type, category, source_label, duplicate_of, now, now,
        ),
    )


def parse_search_keys(raw: str | None) -> list[str]:
    """Parse multi-key queries like `key1+key2+key3` or `key1 key2` while preserving `c++`."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return []
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        inner = cleaned[1:-1].strip()
        return [inner] if inner else []
    parts = [p.strip() for p in re.split(r"(?<!\+)\+(?!\+)|\s+", cleaned) if p.strip()]
    seen: set[str] = set()
    keys: list[str] = []
    for p in parts:
        pl = p.lower()
        if pl not in seen:
            seen.add(pl)
            keys.append(p)
    return keys


def matched_keys_in_texts(keys: Sequence[str], *texts: str | None) -> list[str]:
    """Return subset of `keys` matching case-insensitively across any provided text fields."""
    if not keys:
        return []
    hay = "\n".join(str(t or "") for t in texts).lower()
    return [k for k in keys if k.lower() in hay]


def parse_regex_query(raw: str | None, *, force_regex: bool = False) -> tuple[str | None, int]:
    """Detect `/pattern/[flags]` or `re:pattern`, or wrap raw query when force_regex=True.

    Returns (pattern, re_flags). When regex is not requested, returns (None, 0).
    """
    cleaned = (raw or "").strip()
    if not cleaned:
        return None, 0

    if cleaned.startswith("/") and len(cleaned) >= 2:
        last_slash = cleaned.rfind("/")
        if last_slash > 0:
            pat = cleaned[1:last_slash]
            flag_str = cleaned[last_slash + 1 :]
            if pat and all(ch in "imsx" for ch in flag_str):
                flags = 0 if flag_str else re.IGNORECASE
                if "i" in flag_str:
                    flags |= re.IGNORECASE
                if "m" in flag_str:
                    flags |= re.MULTILINE
                if "s" in flag_str:
                    flags |= re.DOTALL
                if "x" in flag_str:
                    flags |= re.VERBOSE
                return pat, flags

    if cleaned.lower().startswith("re:"):
        pat = cleaned[3:].strip()
        return (pat, re.IGNORECASE) if pat else (None, 0)

    if force_regex:
        return cleaned, re.IGNORECASE
    return None, 0


def _build_file_filter_clauses(
    *,
    status: str | None = "active",
    category: str | None = None,
    ext: str | None = None,
    date_filter: str | None = None,
    sha256_prefix: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
) -> tuple[list[str], list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if status and status.lower() != "all":
        clauses.append("f.status = ?")
        params.append(status)
    if category:
        clauses.append("LOWER(f.category) = LOWER(?)")
        params.append(category)
    if ext:
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        clauses.append("LOWER(f.original_filename) LIKE LOWER(?)")
        params.append(f"%{clean_ext}")
    if date_filter:
        clauses.append("(f.first_seen LIKE ? OR f.current_path LIKE ?)")
        params.extend([f"{date_filter}%", f"%/{date_filter}/%"])
    if sha256_prefix:
        clauses.append("f.sha256 LIKE ?")
        params.append(f"{sha256_prefix.lower()}%")
    if source_label:
        clauses.append("LOWER(f.source_label) = LOWER(?)")
        params.append(source_label)
    if tag:
        clauses.append("EXISTS (SELECT 1 FROM file_tags ft WHERE ft.file_id = f.id AND LOWER(ft.tag) = LOWER(?))")
        params.append(tag)
    return clauses, params


def _regex_snippet(text: str, rx: re.Pattern[str], radius: int = 75) -> str:
    m = rx.search(text)
    if not m:
        return ""
    m_start = m.start()
    m_end = m.end()
    start = max(0, m_start - radius)
    prefix = "..." if start > 0 else ""
    if m_end - m_start > 160:
        # Summarize long/greedy regex spans instead of emitting kilobytes of highlighted text
        head = " ".join(text[m_start : m_start + 70].split())
        tail = " ".join(text[m_end - 70 : m_end].split())
        ctx_before = " ".join(text[start:m_start].split())
        ctx_after = " ".join(text[m_end : min(len(text), m_end + radius)].split())
        suffix = "..." if m_end + radius < len(text) else ""
        return f"{prefix}{ctx_before} [[{head} ... {tail}]] {ctx_after}{suffix}".strip()
    end = min(len(text), m_end + radius)
    suffix = "..." if end < len(text) else ""
    piece = text[start:m_start] + "[[" + text[m_start:m_end] + "]]" + text[m_end:end]
    return prefix + " ".join(piece.split()) + suffix


def search_regex(
    conn: sqlite3.Connection,
    pattern: str,
    *,
    flags: int = re.IGNORECASE,
    category: str | None = None,
    ext: str | None = None,
    date_filter: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
    status: str | None = "active",
    limit: int = 150,
    include_content: bool = True,
) -> dict:
    """Regex search across file metadata (filename/path/tags) and indexed FTS content."""
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        return {"pattern": pattern, "meta_items": [], "fts_items": [], "error": str(exc)}

    clauses, params = _build_file_filter_clauses(
        status=status,
        category=category,
        ext=ext,
        date_filter=date_filter,
        source_label=source_label,
        tag=tag,
    )
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    meta_sql = (
        f"SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
        f"f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, "
        f"COALESCE((SELECT GROUP_CONCAT(ft.tag, ',') FROM file_tags ft WHERE ft.file_id = f.id), '') AS tags "
        f"FROM files f {where_sql} ORDER BY f.mtime DESC, f.id DESC"
    )
    meta_items: list[dict] = []
    for r in conn.execute(meta_sql, params):
        fname = str(r["original_filename"] or "")
        cpath = str(r["current_path"] or "")
        tags_raw = str(r["tags"] or "")
        cat_s = str(r["category"] or "")
        src_s = str(r["source_label"] or "")

        m_name = rx.search(fname)
        m_tags = rx.search(tags_raw)
        m_path = rx.search(cpath)
        m_cat = rx.search(cat_s)
        m_src = rx.search(src_s)
        if not (m_name or m_tags or m_path or m_cat or m_src):
            continue

        rscore = (2.6 if m_name else 0.0) + (1.3 if m_tags else 0.0) + (0.6 if m_path else 0.0) + (0.4 if (m_cat or m_src) else 0.0)
        matched_str = (m_name or m_tags or m_path or m_cat or m_src).group(0)
        d = dict(r)
        d["snippet"] = ""
        d["_matched_keys"] = [matched_str] if matched_str else [pattern]
        d["_regex_score"] = rscore
        meta_items.append(d)
        if len(meta_items) >= limit:
            break

    fts_items: list[dict] = []
    if include_content:
        fts_clauses = list(clauses)
        fts_where = f"WHERE {' AND '.join(fts_clauses)}" if fts_clauses else ""
        fts_sql = (
            f"SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
            f"f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, "
            f"COALESCE((SELECT GROUP_CONCAT(ft.tag, ',') FROM file_tags ft WHERE ft.file_id = f.id), '') AS tags, "
            f"SUBSTR(file_fts.content, 1, 60000) AS _content "
            f"FROM file_fts JOIN files f ON f.id = file_fts.file_id {fts_where} "
            f"ORDER BY f.mtime DESC, f.id DESC"
        )
        for r in conn.execute(fts_sql, params):
            content = str(r["_content"] or "")
            m_body = rx.search(content)
            if not m_body:
                continue
            d = dict(r)
            d.pop("_content", None)
            d["snippet"] = _regex_snippet(content, rx)
            d["_matched_keys"] = [m_body.group(0) or pattern]
            d["_regex_score"] = 1.2 + (2.0 if rx.search(str(r["original_filename"] or "")) else 0.0)
            fts_items.append(d)
            if len(fts_items) >= limit:
                break

    return {"pattern": pattern, "meta_items": meta_items, "fts_items": fts_items, "error": None}


def search_files(
    conn: sqlite3.Connection,
    *,
    query: str | None = None,
    category: str | None = None,
    ext: str | None = None,
    date_filter: str | None = None,
    sha256_prefix: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
    status: str | None = "active",
    limit: int = 50,
) -> list[sqlite3.Row]:
    """Query indexed files by multi-key name/path (full + partial key matches), category, date, hash, or source."""
    clauses, params = _build_file_filter_clauses(
        status=status,
        category=category,
        ext=ext,
        date_filter=date_filter,
        sha256_prefix=sha256_prefix,
        source_label=source_label,
        tag=tag,
    )

    keys = parse_search_keys(query)
    if keys:
        key_ors: list[str] = []
        for k in keys:
            like = f"%{k}%"
            key_ors.append(
                "(LOWER(f.original_filename) LIKE LOWER(?) "
                "OR LOWER(f.current_path) LIKE LOWER(?) "
                "OR LOWER(f.original_path) LIKE LOWER(?) "
                "OR LOWER(f.category) LIKE LOWER(?) "
                "OR LOWER(COALESCE(f.source_label, '')) LIKE LOWER(?) "
                "OR EXISTS (SELECT 1 FROM file_tags ft WHERE ft.file_id = f.id AND LOWER(ft.tag) LIKE LOWER(?)))"
            )
            params.extend([like, like, like, like, like, like])
        clauses.append(f"({' OR '.join(key_ors)})")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    fetch_limit = min(max(limit * 6, 300), 2000) if len(keys) > 1 else limit
    sql = (
        f"SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
        f"f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, "
        f"COALESCE((SELECT GROUP_CONCAT(ft.tag, ',') FROM file_tags ft WHERE ft.file_id = f.id), '') AS tags "
        f"FROM files f {where_sql} ORDER BY f.mtime DESC, f.id DESC LIMIT ?"
    )
    params.append(fetch_limit)
    rows = conn.execute(sql, params).fetchall()

    if len(keys) > 1 and rows:
        def _rank_row(r: sqlite3.Row) -> tuple[int, int, float, int]:
            all_hit = len(
                matched_keys_in_texts(
                    keys,
                    r["original_filename"],
                    r["current_path"],
                    r["category"],
                    r["source_label"],
                    r["tags"],
                )
            )
            name_hit = len(matched_keys_in_texts(keys, r["original_filename"]))
            return (all_hit, name_hit, float(r["mtime"] or 0.0), int(r["id"]))

        rows = sorted(rows, key=_rank_row, reverse=True)[:limit]
    return rows


def get_status_summary(conn: sqlite3.Connection) -> dict:
    """Return summary counts, byte totals, cache size, and recent events."""
    by_status = conn.execute(
        "SELECT status, COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS bytes "
        "FROM files GROUP BY status ORDER BY cnt DESC"
    ).fetchall()
    by_category = conn.execute(
        "SELECT category, COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS bytes "
        "FROM files WHERE status = 'active' GROUP BY category ORDER BY bytes DESC"
    ).fetchall()
    by_source = conn.execute(
        "SELECT source_label, status, COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS bytes "
        "FROM files GROUP BY source_label, status ORDER BY source_label, status"
    ).fetchall()
    cache_cnt = conn.execute("SELECT COUNT(*) FROM hash_cache").fetchone()[0]
    fts_cnt = conn.execute("SELECT COUNT(*) FROM file_content_meta").fetchone()[0]
    emb_cnt = conn.execute("SELECT COUNT(*) FROM file_embeddings").fetchone()[0]
    max_event_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]
    recent_events = conn.execute(
        "SELECT event_time, event_type, source_path, destination_path, details "
        "FROM events ORDER BY id DESC LIMIT 10"
    ).fetchall()
    error_cnt = conn.execute(
        "SELECT COUNT(*) FROM events WHERE event_type = 'error'"
    ).fetchone()[0]
    return {
        "by_status": by_status,
        "by_category": by_category,
        "by_source": by_source,
        "cache_entries": cache_cnt,
        "fts_indexed": fts_cnt,
        "embeddings_count": emb_cnt,
        "max_event_id": max_event_id,
        "error_events": error_cnt,
        "recent_events": recent_events,
    }


def list_duplicates(
    conn: sqlite3.Connection, *, status_filter: str = "all", limit: int = 100
) -> dict:
    """Return quarantined/purged duplicate rows plus multi-copy active hashes."""
    if status_filter == "quarantined":
        status_clause = "f.status = 'duplicate_quarantined'"
    elif status_filter == "purged":
        status_clause = "f.status = 'duplicate_purged'"
    else:
        status_clause = "f.status IN ('duplicate_quarantined', 'duplicate_purged')"

    dup_rows = conn.execute(
        f"SELECT f.id, f.sha256, f.original_filename, f.original_path, f.current_path, "
        f"f.size_bytes, f.status, f.duplicate_of, orig.current_path AS canonical_path "
        f"FROM files f LEFT JOIN files orig ON f.duplicate_of = orig.id "
        f"WHERE {status_clause} ORDER BY f.size_bytes DESC LIMIT ?",
        (limit,),
    ).fetchall()

    cross_groups = conn.execute(
        "SELECT sha256, COUNT(*) AS copies, COALESCE(MAX(size_bytes), 0) AS file_bytes, "
        "GROUP_CONCAT(current_path, ' | ') AS paths "
        "FROM files WHERE status = 'active' "
        "GROUP BY sha256 HAVING copies > 1 "
        "ORDER BY file_bytes DESC LIMIT ?",
        (limit,),
    ).fetchall()

    return {"duplicates": dup_rows, "multi_copy_active": cross_groups}


def find_restore_candidates(conn: sqlite3.Connection, target: str) -> list[sqlite3.Row]:
    """Locate quarantined file(s) matching numeric id, path, or filename."""
    q_statuses = (
        "('duplicate_quarantined', 'quarantined', "
        "'installer_quarantined', 'archive_quarantined')"
    )
    if target.isdigit():
        return conn.execute(
            f"SELECT * FROM files WHERE id = ? AND status IN {q_statuses}",
            (int(target),),
        ).fetchall()
    return conn.execute(
        f"SELECT * FROM files WHERE status IN {q_statuses} "
        "AND (current_path = ? OR original_path = ? OR original_filename = ?) "
        "ORDER BY id DESC",
        (target, target, target),
    ).fetchall()


def get_last_quarantine_source(conn: sqlite3.Connection, file_id: int, sha256: str) -> str | None:
    row = conn.execute(
        "SELECT source_path FROM events "
        "WHERE event_type IN ('manual_quarantined', 'lifecycle_quarantined') "
        "AND sha256 = ? AND (details LIKE ? OR details LIKE ?) "
        "ORDER BY id DESC LIMIT 1",
        (sha256, f"%id={file_id}%", "%"),
    ).fetchone()
    return row["source_path"] if row else None


def mark_restored(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    quarantine_path: Path,
    restored_path: Path,
    sha256: str,
    now: str,
) -> None:
    conn.execute(
        "UPDATE files SET current_path = ?, status = 'active', duplicate_of = NULL, last_seen = ? "
        "WHERE id = ?",
        (str(restored_path), now, file_id),
    )
    record_event(
        conn,
        "restored",
        quarantine_path,
        restored_path,
        sha256,
        f"Restored quarantined file id={file_id}",
    )
    conn.commit()


def get_file_by_id(conn: sqlite3.Connection, file_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()


def get_file_tags(conn: sqlite3.Connection, file_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT tag FROM file_tags WHERE file_id = ? ORDER BY tag",
        (file_id,),
    ).fetchall()
    return [r["tag"] for r in rows]


def get_tags_for_files(
    conn: sqlite3.Connection, file_ids: Sequence[int] | None = None
) -> dict[int, list[str]]:
    """Batch-load tags keyed by file_id (all files when file_ids is None)."""
    tag_map: dict[int, list[str]] = {}
    if file_ids is None:
        rows = conn.execute("SELECT file_id, tag FROM file_tags ORDER BY file_id, tag").fetchall()
        for r in rows:
            tag_map.setdefault(int(r["file_id"]), []).append(str(r["tag"]))
        return tag_map

    ids = list(dict.fromkeys(int(fid) for fid in file_ids))
    if not ids:
        return tag_map
    for start in range(0, len(ids), 900):
        chunk = ids[start : start + 900]
        ph = ", ".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT file_id, tag FROM file_tags WHERE file_id IN ({ph}) ORDER BY tag",
            chunk,
        ).fetchall()
        for r in rows:
            tag_map.setdefault(int(r["file_id"]), []).append(str(r["tag"]))
    return tag_map


def _sync_fts_tags(conn: sqlite3.Connection, file_id: int) -> None:
    tags_str = " ".join(get_file_tags(conn, file_id))
    exists = conn.execute(
        "SELECT rowid FROM file_fts WHERE file_id = ?", (file_id,)
    ).fetchone()
    if exists:
        conn.execute(
            "UPDATE file_fts SET tags = ? WHERE file_id = ?",
            (tags_str, file_id),
        )
    else:
        row = get_file_by_id(conn, file_id)
        if row:
            conn.execute(
                "INSERT INTO file_fts(file_id, filename, category, tags, content) VALUES (?, ?, ?, ?, '')",
                (file_id, row["original_filename"], row["category"], tags_str),
            )


def add_file_tag(conn: sqlite3.Connection, file_id: int, tag: str) -> list[str]:
    clean = tag.strip()
    if not clean:
        raise ValueError("Tag cannot be empty")
    if not get_file_by_id(conn, file_id):
        raise LookupError(f"No file found with id={file_id}")
    conn.execute(
        "INSERT OR IGNORE INTO file_tags(file_id, tag, created_at) VALUES (?, ?, ?)",
        (file_id, clean, datetime.now().isoformat(timespec="seconds")),
    )
    _sync_fts_tags(conn, file_id)
    conn.commit()
    return get_file_tags(conn, file_id)


def remove_file_tag(conn: sqlite3.Connection, file_id: int, tag: str) -> list[str]:
    clean = tag.strip()
    if not get_file_by_id(conn, file_id):
        raise LookupError(f"No file found with id={file_id}")
    conn.execute(
        "DELETE FROM file_tags WHERE file_id = ? AND tag = ?",
        (file_id, clean),
    )
    _sync_fts_tags(conn, file_id)
    conn.commit()
    return get_file_tags(conn, file_id)


def is_content_cached(
    conn: sqlite3.Connection, file_id: int, size_bytes: int, mtime: float
) -> bool:
    row = conn.execute(
        "SELECT size_bytes, mtime FROM file_content_meta WHERE file_id = ?",
        (file_id,),
    ).fetchone()
    return bool(row and row["size_bytes"] == size_bytes and abs(row["mtime"] - mtime) < 1e-6)


def upsert_file_content(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    filename: str,
    category: str,
    size_bytes: int,
    mtime: float,
    extractor: str,
    content: str,
) -> None:
    tags_str = " ".join(get_file_tags(conn, file_id))
    conn.execute("DELETE FROM file_fts WHERE file_id = ?", (file_id,))
    conn.execute(
        "INSERT INTO file_fts(file_id, filename, category, tags, content) VALUES (?, ?, ?, ?, ?)",
        (file_id, filename, category, tags_str, content),
    )
    conn.execute(
        "INSERT INTO file_content_meta(file_id, size_bytes, mtime, extractor, char_count, indexed_at) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(file_id) DO UPDATE SET "
        "size_bytes=excluded.size_bytes, mtime=excluded.mtime, extractor=excluded.extractor, "
        "char_count=excluded.char_count, indexed_at=excluded.indexed_at",
        (file_id, size_bytes, mtime, extractor, len(content), datetime.now().isoformat(timespec="seconds")),
    )


def list_active_files_for_indexing(
    conn: sqlite3.Connection,
    *,
    category: str | None = None,
    ext: str | None = None,
    source_label: str | None = None,
    limit: int | None = None,
) -> list[sqlite3.Row]:
    clauses = ["status = 'active'"]
    params: list[object] = []
    if category:
        clauses.append("LOWER(category) = LOWER(?)")
        params.append(category)
    if ext:
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        clauses.append("LOWER(original_filename) LIKE LOWER(?)")
        params.append(f"%{clean_ext}")
    if source_label:
        clauses.append("LOWER(source_label) = LOWER(?)")
        params.append(source_label)

    sql = (
        f"SELECT id, current_path, original_filename, category, size_bytes, mtime "
        f"FROM files WHERE {' AND '.join(clauses)} ORDER BY id DESC"
    )
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def _build_safe_fts_query(raw: str, *, phrase: bool = False, allow_partial: bool = True) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if phrase:
        escaped = cleaned.replace('"', '""')
        return f'"{escaped}"'
    # Preserve explicit quoted phrases if balanced; otherwise quote individual tokens safely
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        inner = cleaned[1:-1].replace('"', '""')
        return f'"{inner}"'
    tokens = parse_search_keys(cleaned)
    quoted = ['"' + tok.replace('"', '""') + '"' for tok in tokens]
    if allow_partial and len(quoted) > 1:
        return " OR ".join(quoted)
    return " ".join(quoted)


def fetch_fts_snippets(
    conn: sqlite3.Connection,
    query: str,
    file_ids: Sequence[int],
    *,
    phrase: bool = False,
    allow_partial: bool = True,
) -> dict[int, str]:
    """Fetch highlighted FTS5 snippets only for the requested file_ids."""
    ids = list(dict.fromkeys(int(fid) for fid in file_ids))
    if not ids:
        return {}
    fts_expr = _build_safe_fts_query(query, phrase=phrase, allow_partial=allow_partial)
    if not fts_expr:
        return {}
    out: dict[int, str] = {}
    for start in range(0, len(ids), 450):
        chunk = ids[start : start + 450]
        ph = ", ".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT file_id, snippet(file_fts, 4, '[[', ']]', '...', 24) AS snippet "
            f"FROM file_fts WHERE file_fts MATCH ? AND file_id IN ({ph})",
            [fts_expr, *chunk],
        ).fetchall()
        for r in rows:
            out[int(r["file_id"])] = str(r["snippet"] or "")
    return out


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    *,
    phrase: bool = False,
    category: str | None = None,
    ext: str | None = None,
    date_filter: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
    status: str | None = "active",
    limit: int = 50,
    allow_partial: bool = True,
    include_snippet: bool = True,
    include_preview: bool = False,
) -> list[dict]:
    """Full-text FTS5 search supporting multi-key partial matching and lazy highlighted snippets."""
    keys = [query.strip()[1:-1]] if phrase and query.strip() else parse_search_keys(query)
    fts_expr = _build_safe_fts_query(query, phrase=phrase, allow_partial=allow_partial)
    if not fts_expr:
        return []

    clauses, params = _build_file_filter_clauses(
        status=status,
        category=category,
        ext=ext,
        date_filter=date_filter,
        source_label=source_label,
        tag=tag,
    )
    clauses.insert(0, "file_fts MATCH ?")
    params.insert(0, fts_expr)

    fetch_limit = min(max(limit * 4, 250), 1000) if (not phrase and len(keys) > 1) else limit
    sql = (
        "SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
        "f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, "
        "COALESCE((SELECT GROUP_CONCAT(ft.tag, ',') FROM file_tags ft WHERE ft.file_id = f.id), '') AS tags, "
        "bm25(file_fts) AS _bm25 "
        "FROM file_fts "
        "JOIN files f ON f.id = file_fts.file_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY bm25(file_fts) LIMIT ?"
    )
    params.append(fetch_limit)
    raw_rows = conn.execute(sql, params).fetchall()
    if not raw_rows:
        return []

    items = [dict(r) for r in raw_rows]

    if not phrase and len(keys) > 1:
        cand_ids = {int(it["id"]) for it in items}
        fts_hits_by_key: dict[str, set[int]] = {}
        for k in keys:
            k_expr = _build_safe_fts_query(k, phrase=True)
            if not k_expr:
                fts_hits_by_key[k] = set()
                continue
            try:
                hits = {
                    int(hr[0])
                    for hr in conn.execute(
                        "SELECT file_id FROM file_fts WHERE file_fts MATCH ?",
                        (k_expr,),
                    ).fetchall()
                }
                fts_hits_by_key[k] = hits & cand_ids
            except sqlite3.OperationalError:
                fts_hits_by_key[k] = set()

        for it in items:
            fid = int(it["id"])
            meta_hits = set(
                matched_keys_in_texts(
                    keys,
                    it["original_filename"],
                    it["current_path"],
                    it["category"],
                    it["source_label"],
                    it["tags"],
                )
            )
            it["_matched_keys"] = [
                k for k in keys if (k in meta_hits or fid in fts_hits_by_key.get(k, ()))
            ]
        items.sort(
            key=lambda it: (-len(it.get("_matched_keys") or []), float(it["_bm25"]))
        )
        items = items[:limit]
    elif keys:
        for it in items:
            it["_matched_keys"] = list(keys)

    if include_snippet and items:
        snips = fetch_fts_snippets(
            conn,
            query,
            [int(it["id"]) for it in items],
            phrase=phrase,
            allow_partial=allow_partial,
        )
        for it in items:
            it["snippet"] = snips.get(int(it["id"]), "")
    else:
        for it in items:
            it["snippet"] = ""

    if include_preview and items:
        ids = [int(it["id"]) for it in items]
        ph = ", ".join("?" for _ in ids)
        prev_map = {
            int(pr[0]): str(pr[1] or "")
            for pr in conn.execute(
                f"SELECT file_id, SUBSTR(content, 1, 25000) FROM file_fts WHERE file_id IN ({ph})",
                ids,
            ).fetchall()
        }
        for it in items:
            it["_preview"] = prev_map.get(int(it["id"]), "")

    return items


def mark_manual_quarantined(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    source_path: Path,
    quarantine_path: Path,
    sha256: str,
    now: str,
) -> None:
    conn.execute(
        "UPDATE files SET current_path = ?, status = 'quarantined', last_seen = ? WHERE id = ?",
        (str(quarantine_path), now, file_id),
    )
    remove_file_from_indexes(conn, file_id)
    record_event(
        conn,
        "manual_quarantined",
        source_path,
        quarantine_path,
        sha256,
        f"Quarantined from explorer UI id={file_id}",
    )
    conn.commit()


def upsert_provenance(
    conn: sqlite3.Connection,
    *,
    target_path: Path | str,
    file_id: int | None = None,
    origin_url: str | None = None,
    referrer: str | None = None,
    tab_title: str | None = None,
    mime_type: str | None = None,
    file_size: int | None = None,
    source_app: str | None = None,
    cmdline: str | None = None,
) -> int:
    """Insert or update provenance metadata for a file or pending download path."""
    t_str = str(target_path)
    now = datetime.now().isoformat(timespec="seconds")
    existing = None
    if file_id is not None:
        existing = conn.execute(
            "SELECT * FROM file_provenance WHERE file_id = ? ORDER BY id DESC LIMIT 1",
            (file_id,),
        ).fetchone()
    if existing is None:
        existing = conn.execute(
            "SELECT * FROM file_provenance WHERE target_path = ? ORDER BY id DESC LIMIT 1",
            (t_str,),
        ).fetchone()

    if existing is not None:
        conn.execute(
            "UPDATE file_provenance SET "
            "file_id = COALESCE(?, file_id), "
            "target_path = ?, "
            "origin_url = COALESCE(NULLIF(?, ''), origin_url), "
            "referrer = COALESCE(NULLIF(?, ''), referrer), "
            "tab_title = COALESCE(NULLIF(?, ''), tab_title), "
            "mime_type = COALESCE(NULLIF(?, ''), mime_type), "
            "file_size = COALESCE(?, file_size), "
            "source_app = COALESCE(NULLIF(?, ''), source_app), "
            "cmdline = COALESCE(NULLIF(?, ''), cmdline), "
            "captured_at = ? "
            "WHERE id = ?",
            (
                file_id, t_str, origin_url or "", referrer or "", tab_title or "",
                mime_type or "", file_size, source_app or "", cmdline or "", now, existing["id"],
            ),
        )
        return int(existing["id"])

    cur = conn.execute(
        "INSERT INTO file_provenance(file_id, target_path, origin_url, referrer, tab_title, "
        "mime_type, file_size, source_app, cmdline, captured_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            file_id, t_str, origin_url, referrer, tab_title,
            mime_type, file_size, source_app, cmdline, now,
        ),
    )
    return int(cur.lastrowid)


def get_provenance_for_path(conn: sqlite3.Connection, path: Path | str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM file_provenance WHERE target_path = ? ORDER BY id DESC LIMIT 1",
        (str(path),),
    ).fetchone()


def get_provenance_for_file(
    conn: sqlite3.Connection, file_id: int, current_path: Path | str | None = None
) -> sqlite3.Row | None:
    row = conn.execute(
        "SELECT * FROM file_provenance WHERE file_id = ? ORDER BY id DESC LIMIT 1",
        (file_id,),
    ).fetchone()
    if row is None and current_path is not None:
        row = get_provenance_for_path(conn, current_path)
    return row


def check_preflight_duplicate(
    conn: sqlite3.Connection,
    *,
    origin_url: str | None = None,
    filename: str | None = None,
    file_size: int | None = None,
) -> dict:
    """Check at 0 bytes whether a download matches an active indexed file or URL+size."""
    clean_url = (origin_url or "").strip()
    clean_name = Path(filename).name if filename else ""
    valid_size = file_size if (file_size is not None and file_size > 0) else None

    # 1. Exact origin_url (+ file_size when known) match against active files
    if clean_url:
        rows = conn.execute(
            "SELECT f.id AS file_id, f.current_path, f.sha256, f.size_bytes, fp.file_size "
            "FROM file_provenance fp "
            "JOIN files f ON (fp.file_id = f.id OR fp.target_path = f.current_path) "
            "WHERE fp.origin_url = ? AND f.status = 'active' "
            "ORDER BY f.id DESC",
            (clean_url,),
        ).fetchall()
        for r in rows:
            if not Path(r["current_path"]).exists():
                continue
            if valid_size is not None and r["size_bytes"] not in (None, valid_size):
                continue
            return {
                "duplicate": True,
                "action": "cancel",
                "reason": "origin_url_and_size" if valid_size is not None else "origin_url",
                "existing_path": r["current_path"],
                "sha256": r["sha256"],
                "file_id": r["file_id"],
            }

    # 2. Fallback exact (original_filename, size_bytes) match when file_size > 0
    if clean_name and valid_size is not None:
        rows = conn.execute(
            "SELECT id AS file_id, current_path, sha256 FROM files "
            "WHERE original_filename = ? AND size_bytes = ? AND status = 'active' "
            "ORDER BY id DESC",
            (clean_name, valid_size),
        ).fetchall()
        for r in rows:
            if Path(r["current_path"]).exists():
                return {
                    "duplicate": True,
                    "action": "cancel",
                    "reason": "filename_and_size",
                    "existing_path": r["current_path"],
                    "sha256": r["sha256"],
                    "file_id": r["file_id"],
                }

    return {
        "duplicate": False,
        "action": "allow",
        "reason": "unique",
        "existing_path": None,
        "sha256": None,
        "file_id": None,
    }


def upsert_archive_audit(
    conn: sqlite3.Connection,
    *,
    archive_file_id: int,
    classification: str,
    extracted_dir: str | None,
    total_members: int,
    matched_members: int,
    modified_members: int,
    missing_members: int,
    members: list[dict],
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO archive_audit(archive_file_id, classification, extracted_dir, "
        "total_members, matched_members, modified_members, missing_members, checked_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(archive_file_id) DO UPDATE SET "
        "classification=excluded.classification, extracted_dir=excluded.extracted_dir, "
        "total_members=excluded.total_members, matched_members=excluded.matched_members, "
        "modified_members=excluded.modified_members, missing_members=excluded.missing_members, "
        "checked_at=excluded.checked_at",
        (
            archive_file_id,
            classification,
            extracted_dir,
            total_members,
            matched_members,
            modified_members,
            missing_members,
            now,
        ),
    )
    conn.execute("DELETE FROM archive_members WHERE archive_file_id = ?", (archive_file_id,))
    for m in members:
        conn.execute(
            "INSERT INTO archive_members(archive_file_id, member_path, size_bytes, crc32, "
            "matched_file_id, matched_path, match_status, checked_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                archive_file_id,
                m["member_path"],
                m["size_bytes"],
                m.get("crc32"),
                m.get("matched_file_id"),
                m.get("matched_path"),
                m["match_status"],
                now,
            ),
        )


def upsert_lifecycle_artifact(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    artifact_kind: str,
    ttl_days: int,
    age_days: float,
    classification: str,
    runbook_path: str | None = None,
    quarantine_path: str | None = None,
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO lifecycle_artifacts(file_id, artifact_kind, ttl_days, age_days, "
        "classification, runbook_path, quarantine_path, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(file_id) DO UPDATE SET "
        "artifact_kind=excluded.artifact_kind, ttl_days=excluded.ttl_days, age_days=excluded.age_days, "
        "classification=excluded.classification, "
        "runbook_path=COALESCE(excluded.runbook_path, lifecycle_artifacts.runbook_path), "
        "quarantine_path=COALESCE(excluded.quarantine_path, lifecycle_artifacts.quarantine_path), "
        "updated_at=excluded.updated_at",
        (
            file_id,
            artifact_kind,
            ttl_days,
            age_days,
            classification,
            runbook_path,
            quarantine_path,
            now,
        ),
    )


def mark_lifecycle_quarantined(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    new_status: str,
    source_path: Path,
    quarantine_path: Path,
    sha256: str,
    details: str,
    now: str,
) -> None:
    conn.execute(
        "UPDATE files SET current_path = ?, status = ?, last_seen = ? WHERE id = ?",
        (str(quarantine_path), new_status, now, file_id),
    )
    remove_file_from_indexes(conn, file_id)
    record_event(conn, "lifecycle_quarantined", source_path, quarantine_path, sha256, details)
    conn.commit()


def remove_file_from_indexes(conn: sqlite3.Connection, file_id: int) -> None:
    """Purge FTS5, embedding, and pending AI suggestion entries for a moved/deleted file."""
    conn.execute("DELETE FROM file_fts WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM file_content_meta WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM file_embeddings WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM file_knn_edges WHERE src_file_id = ? OR dst_file_id = ?", (file_id, file_id))
    conn.execute("DELETE FROM ai_suggestions WHERE file_id = ? AND status = 'suggested'", (file_id,))


def cleanup_inactive_indexes(conn: sqlite3.Connection) -> dict[str, int]:
    """Remove stale index/embedding rows belonging to non-active (quarantined/purged/deleted) files."""
    cur_emb = conn.execute(
        "DELETE FROM file_embeddings WHERE file_id NOT IN (SELECT id FROM files WHERE status = 'active')"
    ).rowcount
    conn.execute(
        "DELETE FROM file_knn_edges WHERE src_file_id NOT IN (SELECT id FROM files WHERE status = 'active') "
        "OR dst_file_id NOT IN (SELECT id FROM files WHERE status = 'active')"
    )
    cur_meta = conn.execute(
        "DELETE FROM file_content_meta WHERE file_id NOT IN (SELECT id FROM files WHERE status = 'active')"
    ).rowcount
    cur_fts = conn.execute(
        "DELETE FROM file_fts WHERE file_id NOT IN (SELECT id FROM files WHERE status = 'active')"
    ).rowcount
    cur_sugg = conn.execute(
        "DELETE FROM ai_suggestions WHERE status = 'suggested' AND file_id NOT IN (SELECT id FROM files WHERE status = 'active')"
    ).rowcount
    return {
        "embeddings_removed": int(cur_emb or 0),
        "content_removed": int(cur_meta or 0),
        "fts_removed": int(cur_fts or 0),
        "suggestions_removed": int(cur_sugg or 0),
    }


def reconcile_missing_active_files(conn: sqlite3.Connection) -> int:
    """Mark active records whose disk path vanished as deleted_missing and purge their indexes."""
    rows = conn.execute(
        "SELECT id, sha256, current_path FROM files WHERE status = 'active'"
    ).fetchall()
    now = datetime.now().isoformat(timespec="seconds")
    removed = 0
    for r in rows:
        p = Path(r["current_path"])
        if p.exists():
            continue
        fid = int(r["id"])
        conn.execute(
            "UPDATE files SET status = 'deleted_missing', last_seen = ? WHERE id = ?",
            (now, fid),
        )
        remove_file_from_indexes(conn, fid)
        record_event(
            conn,
            "deleted_missing",
            p,
            None,
            r["sha256"],
            "File removed or moved externally; purged from FTS5 & AI indexes",
        )
        removed += 1
    if removed:
        conn.commit()
    return removed


def load_sqlite_vec(conn: sqlite3.Connection) -> bool:
    """Load optional `sqlite_vec` extension if installed, returning True when active."""
    try:
        import sqlite_vec  # type: ignore

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return True
    except Exception:
        return False


def encode_vector(vec: Sequence[float]) -> bytes:
    return array.array("f", (float(x) for x in vec)).tobytes()


def decode_vector(blob: bytes) -> list[float]:
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def is_embedding_cached(
    conn: sqlite3.Connection, file_id: int, model: str, size_bytes: int, mtime: float
) -> bool:
    row = conn.execute(
        "SELECT model, size_bytes, mtime FROM file_embeddings WHERE file_id = ?",
        (file_id,),
    ).fetchone()
    return bool(
        row
        and row["model"] == model
        and row["size_bytes"] == size_bytes
        and abs(row["mtime"] - mtime) < 1e-6
    )


def upsert_file_embedding(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    model: str,
    vector: Sequence[float],
    size_bytes: int,
    mtime: float,
) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    blob = encode_vector(vector)
    conn.execute(
        "INSERT INTO file_embeddings(file_id, model, dims, size_bytes, mtime, vector_blob, embedded_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(file_id) DO UPDATE SET "
        "model=excluded.model, dims=excluded.dims, size_bytes=excluded.size_bytes, "
        "mtime=excluded.mtime, vector_blob=excluded.vector_blob, embedded_at=excluded.embedded_at",
        (file_id, model, len(vector), size_bytes, mtime, blob, now),
    )


def list_file_embedding_nodes(
    conn: sqlite3.Connection, *, category: str | None = None
) -> list[sqlite3.Row]:
    """List active embedded file metadata (excluding vector_blob for lightweight graph assembly)."""
    clauses = ["f.status = 'active'"]
    params: list[object] = []
    if category:
        clauses.append("LOWER(f.category) = LOWER(?)")
        params.append(category)
    return conn.execute(
        "SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
        "f.size_bytes, f.category, f.source_label, f.status, f.first_seen, "
        "fe.model, fe.dims "
        "FROM file_embeddings fe "
        "JOIN files f ON f.id = fe.file_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY f.id DESC",
        params,
    ).fetchall()


def list_file_embeddings(
    conn: sqlite3.Connection, *, category: str | None = None
) -> list[sqlite3.Row]:
    clauses = ["f.status = 'active'"]
    params: list[object] = []
    if category:
        clauses.append("LOWER(f.category) = LOWER(?)")
        params.append(category)
    return conn.execute(
        "SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
        "f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, "
        "fe.model, fe.dims, fe.vector_blob "
        "FROM file_embeddings fe "
        "JOIN files f ON f.id = fe.file_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY f.id DESC",
        params,
    ).fetchall()


def upsert_ai_suggestion(
    conn: sqlite3.Connection,
    *,
    file_id: int,
    suggestion_type: str,
    value: str,
    confidence: float | None,
    model: str,
) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    clean = value.strip()
    conn.execute(
        "INSERT INTO ai_suggestions(file_id, suggestion_type, value, confidence, model, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, 'suggested', ?) "
        "ON CONFLICT(file_id, suggestion_type, value) DO UPDATE SET "
        "confidence=excluded.confidence, model=excluded.model, created_at=excluded.created_at",
        (file_id, suggestion_type, clean, confidence, model, now),
    )
    row = conn.execute(
        "SELECT id FROM ai_suggestions WHERE file_id = ? AND suggestion_type = ? AND value = ?",
        (file_id, suggestion_type, clean),
    ).fetchone()
    return int(row["id"])


def list_ai_suggestions(
    conn: sqlite3.Connection, *, file_id: int | None = None, limit: int = 100
) -> list[sqlite3.Row]:
    clauses = []
    params: list[object] = []
    if file_id is not None:
        clauses.append("s.file_id = ?")
        params.append(file_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    return conn.execute(
        "SELECT s.*, f.original_filename, f.current_path "
        "FROM ai_suggestions s JOIN files f ON f.id = s.file_id "
        f"{where} ORDER BY s.id DESC LIMIT ?",
        params,
    ).fetchall()


def accept_ai_suggestion(conn: sqlite3.Connection, suggestion_id: int) -> dict:
    row = conn.execute(
        "SELECT * FROM ai_suggestions WHERE id = ?", (suggestion_id,)
    ).fetchone()
    if not row:
        raise LookupError(f"No AI suggestion found with id={suggestion_id}")
    if row["suggestion_type"] == "tag":
        add_file_tag(conn, int(row["file_id"]), row["value"])
    conn.execute(
        "UPDATE ai_suggestions SET status = 'accepted' WHERE id = ?",
        (suggestion_id,),
    )
    conn.commit()
    return {"id": suggestion_id, "file_id": row["file_id"], "type": row["suggestion_type"], "value": row["value"]}


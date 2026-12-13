"""Read-only .zip/.tar.* manifest inspection, extracted-folder parity, and provenance inheritance."""
from __future__ import annotations

import hashlib
import sqlite3
import tarfile
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from omnivault.core.provenance import capture_provenance
from omnivault.core.xattr_manager import read_provenance_xattrs
from omnivault.db.repository import get_provenance_for_file, upsert_archive_audit

TAR_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz", ".tar")


@dataclass(frozen=True)
class ArchiveMember:
    member_path: str
    size_bytes: int
    crc32: int | None = None
    sha256: str | None = None


def is_supported_archive(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith(".zip") or low.endswith(TAR_SUFFIXES)


def archive_stem(path: Path) -> str:
    low = path.name.lower()
    for suf in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if low.endswith(suf):
            return path.name[: -len(suf)]
    return path.stem


def _normalize_member_path(raw: str) -> str | None:
    cleaned = raw.replace("\\", "/").lstrip("./")
    if not cleaned:
        return None
    parts = PurePosixPath(cleaned).parts
    if not parts or ".." in parts or parts[0].startswith("/"):
        return None
    return "/".join(parts)


def crc32_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _sha256_bytes_stream(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def read_archive_manifest(
    archive_path: Path, *, include_tar_sha256: bool = False
) -> list[ArchiveMember]:
    """Read archive member paths, sizes, and CRCs without extracting to disk."""
    low = archive_path.name.lower()
    members: list[ArchiveMember] = []

    if low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = _normalize_member_path(info.filename)
                if norm:
                    members.append(
                        ArchiveMember(
                            member_path=norm,
                            size_bytes=int(info.file_size),
                            crc32=int(info.CRC) & 0xFFFFFFFF,
                        )
                    )
        return members

    if low.endswith(TAR_SUFFIXES):
        with tarfile.open(archive_path, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                norm = _normalize_member_path(m.name)
                if not norm:
                    continue
                digest = None
                if include_tar_sha256:
                    extracted = tf.extractfile(m)
                    if extracted is not None:
                        digest = _sha256_bytes_stream(extracted)
                members.append(
                    ArchiveMember(
                        member_path=norm,
                        size_bytes=int(m.size),
                        crc32=None,
                        sha256=digest,
                    )
                )
        return members

    raise ValueError(f"Unsupported archive format: {archive_path}")


def _common_top_prefix(members: list[ArchiveMember]) -> str | None:
    tops = {PurePosixPath(m.member_path).parts[0] for m in members if "/" in m.member_path}
    if len(tops) == 1 and all("/" in m.member_path for m in members):
        return next(iter(tops))
    return None


def _candidate_dirs_for_archive(
    archive_path: Path,
    original_path: Path | None,
    search_dirs: list[Path],
    members: list[ArchiveMember],
) -> list[Path]:
    stem = archive_stem(archive_path)
    top = _common_top_prefix(members)
    names = [stem] + ([top] if top and top != stem else [])

    roots: list[Path] = [archive_path.parent]
    if original_path is not None:
        roots.append(original_path.parent)
    roots.extend(search_dirs)

    seen: set[Path] = set()
    dirs: list[Path] = []
    for root in roots:
        for name in names:
            cand = (root / name).resolve()
            if cand not in seen and cand.exists() and cand.is_dir():
                seen.add(cand)
                dirs.append(cand)
    return dirs


def _verify_member_on_disk(
    member: ArchiveMember,
    candidate_dir: Path | None,
    top_prefix: str | None,
    conn: sqlite3.Connection,
) -> dict:
    """Compare one archive member against candidate extracted dir or indexed DB files."""
    candidates: list[Path] = []
    if candidate_dir is not None:
        candidates.append(candidate_dir / member.member_path)
        if top_prefix and member.member_path.startswith(top_prefix + "/"):
            stripped = member.member_path[len(top_prefix) + 1 :]
            candidates.append(candidate_dir / stripped)

    for fp in candidates:
        if fp.exists() and fp.is_file():
            sz = fp.stat().st_size
            if sz != member.size_bytes:
                return {
                    "member_path": member.member_path,
                    "size_bytes": member.size_bytes,
                    "crc32": member.crc32,
                    "matched_file_id": None,
                    "matched_path": str(fp),
                    "match_status": "modified",
                }
            if member.crc32 is not None and crc32_file(fp) != member.crc32:
                return {
                    "member_path": member.member_path,
                    "size_bytes": member.size_bytes,
                    "crc32": member.crc32,
                    "matched_file_id": None,
                    "matched_path": str(fp),
                    "match_status": "modified",
                }
            row = conn.execute(
                "SELECT id FROM files WHERE current_path = ? AND status = 'active'",
                (str(fp),),
            ).fetchone()
            return {
                "member_path": member.member_path,
                "size_bytes": member.size_bytes,
                "crc32": member.crc32,
                "matched_file_id": int(row["id"]) if row else None,
                "matched_path": str(fp),
                "match_status": "matched",
            }

    # Fallback: match active indexed files by basename + size (+ CRC32 check)
    base = PurePosixPath(member.member_path).name
    rows = conn.execute(
        "SELECT id, current_path FROM files "
        "WHERE original_filename = ? AND size_bytes = ? AND status = 'active'",
        (base, member.size_bytes),
    ).fetchall()
    for r in rows:
        fp = Path(r["current_path"])
        if not fp.exists():
            continue
        if member.crc32 is not None and crc32_file(fp) != member.crc32:
            continue
        return {
            "member_path": member.member_path,
            "size_bytes": member.size_bytes,
            "crc32": member.crc32,
            "matched_file_id": int(r["id"]),
            "matched_path": str(fp),
            "match_status": "matched",
        }

    return {
        "member_path": member.member_path,
        "size_bytes": member.size_bytes,
        "crc32": member.crc32,
        "matched_file_id": None,
        "matched_path": None,
        "match_status": "missing",
    }


def inspect_archive_parity(
    conn: sqlite3.Connection,
    archive_row: sqlite3.Row,
    *,
    search_dirs: list[Path] | None = None,
    link_provenance: bool = False,
) -> dict:
    """Compare a single archive row against extracted folders & indexed files."""
    archive_id = int(archive_row["id"])
    archive_path = Path(archive_row["current_path"])
    orig_path = Path(archive_row["original_path"]) if archive_row["original_path"] else None
    members = read_archive_manifest(archive_path)
    top_prefix = _common_top_prefix(members)
    cand_dirs = _candidate_dirs_for_archive(
        archive_path, orig_path, search_dirs or [], members
    )

    best_results: list[dict] = []
    best_dir: Path | None = None
    best_score = (-1, -1)

    for cdir in (cand_dirs or [None]):
        cur = [_verify_member_on_disk(m, cdir, top_prefix, conn) for m in members]
        matched_n = sum(1 for r in cur if r["match_status"] == "matched")
        modified_n = sum(1 for r in cur if r["match_status"] == "modified")
        score = (matched_n, -modified_n)
        if score > best_score:
            best_score = score
            best_results = cur
            best_dir = cdir

    total = len(members)
    matched = sum(1 for r in best_results if r["match_status"] == "matched")
    modified = sum(1 for r in best_results if r["match_status"] == "modified")
    missing = total - matched - modified

    if total > 0 and matched == total:
        classification = "exact_match"
    elif matched > 0 or modified > 0 or best_dir is not None:
        classification = "partial_or_modified"
    else:
        classification = "unextracted_archive"

    upsert_archive_audit(
        conn,
        archive_file_id=archive_id,
        classification=classification,
        extracted_dir=str(best_dir) if best_dir else None,
        total_members=total,
        matched_members=matched,
        modified_members=modified,
        missing_members=missing,
        members=best_results,
    )

    inherited = 0
    if link_provenance and classification == "exact_match":
        prov = get_provenance_for_file(conn, archive_id, archive_path)
        xattrs = read_provenance_xattrs(archive_path) if archive_path.exists() else {}
        origin_url = (prov["origin_url"] if prov else None) or xattrs.get("origin_url")
        referrer = (prov["referrer"] if prov else None) or xattrs.get("referrer")
        tab_title = (prov["tab_title"] if prov else None) or xattrs.get("tab_title")
        if origin_url or tab_title:
            for item in best_results:
                if item["match_status"] == "matched" and item["matched_path"]:
                    capture_provenance(
                        conn,
                        Path(item["matched_path"]),
                        file_id=item["matched_file_id"],
                        origin_url=origin_url,
                        referrer=referrer,
                        tab_title=tab_title,
                        source_app=f"extracted_from:{archive_path.name}",
                        write_xattr=True,
                    )
                    inherited += 1

    conn.commit()
    return {
        "file_id": archive_id,
        "archive_path": str(archive_path),
        "classification": classification,
        "extracted_dir": str(best_dir) if best_dir else None,
        "total_members": total,
        "matched_members": matched,
        "modified_members": modified,
        "missing_members": missing,
        "provenance_inherited": inherited,
    }


def find_orphan_extracted_dirs(
    conn: sqlite3.Connection, search_dirs: list[Path]
) -> list[dict]:
    """Detect subdirectories in `search_dirs` with no corresponding archive in SQLite."""
    rows = conn.execute(
        "SELECT current_path, original_filename FROM files WHERE status = 'active'"
    ).fetchall()
    known_stems = {
        archive_stem(Path(r["current_path"]))
        for r in rows
        if is_supported_archive(Path(r["current_path"]))
    }

    orphans: list[dict] = []
    for root in search_dirs:
        if not root.exists() or not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if (
                child.is_dir()
                and not child.name.startswith(".")
                and child.name not in known_stems
                and any(p.is_file() for p in child.rglob("*"))
            ):
                orphans.append(
                    {
                        "classification": "orphan_extracted",
                        "directory": str(child),
                    }
                )
    return orphans


def audit_archives(
    conn: sqlite3.Connection,
    *,
    search_dirs: list[Path] | None = None,
    limit: int | None = None,
    link_provenance: bool = False,
) -> dict:
    """Audit all active `.zip`/`.tar.*` archives in SQLite against extracted directories."""
    sql = (
        "SELECT * FROM files WHERE status = 'active' "
        "AND (LOWER(original_filename) LIKE '%.zip' "
        "OR LOWER(original_filename) LIKE '%.tar.gz' "
        "OR LOWER(original_filename) LIKE '%.tgz' "
        "OR LOWER(original_filename) LIKE '%.tar.bz2' "
        "OR LOWER(original_filename) LIKE '%.tar.xz' "
        "OR LOWER(original_filename) LIKE '%.tar') "
        "ORDER BY id DESC"
    )
    params: list[object] = []
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(sql, params).fetchall()

    results: list[dict] = []
    errors = 0
    for row in rows:
        p = Path(row["current_path"])
        if not p.exists():
            continue
        try:
            results.append(
                inspect_archive_parity(
                    conn,
                    row,
                    search_dirs=search_dirs,
                    link_provenance=link_provenance,
                )
            )
        except Exception:
            errors += 1

    orphans = find_orphan_extracted_dirs(conn, search_dirs or [])
    return {"archives": results, "orphans": orphans, "errors": errors}


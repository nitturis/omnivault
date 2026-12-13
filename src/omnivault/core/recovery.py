"""SQLite hot backup, full rebuild from DataVault + xattrs, recovery, and benchmarks."""
from __future__ import annotations

import mimetypes
import os
import sqlite3
import tempfile
import time
from datetime import datetime
from pathlib import Path

from omnivault.config import APP_DIR, resolve_source_targets
from omnivault.core.classifier import category_for
from omnivault.core.hasher import sha256_file
from omnivault.core.xattr_manager import read_provenance_xattrs, write_provenance_xattrs
from omnivault.db.repository import (
    connect_db,
    record_event,
    upsert_active_file,
    upsert_hash_cache,
    upsert_provenance,
)


def backup_database(
    db_path: Path,
    *,
    out_path: Path | None = None,
    backup_dir: Path | None = None,
) -> dict:
    """Create an online WAL-consistent SQLite backup and verify integrity."""
    src = db_path.expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Database does not exist: {src}")

    if out_path is not None:
        dst = out_path.expanduser().resolve()
    else:
        bdir = (backup_dir or (src.parent / "backups")).expanduser().resolve()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = bdir / f"omnivault_{stamp}.db"
    dst.parent.mkdir(parents=True, exist_ok=True)

    src_conn = sqlite3.connect(src)
    dst_conn = sqlite3.connect(dst)
    try:
        src_conn.backup(dst_conn)
        check_row = dst_conn.execute("PRAGMA integrity_check").fetchone()
        integrity = str(check_row[0]) if check_row else "unknown"
        file_count = dst_conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    finally:
        dst_conn.close()
        src_conn.close()

    return {
        "source": str(src),
        "backup_path": str(dst),
        "size_bytes": dst.stat().st_size,
        "integrity": integrity,
        "file_records": int(file_count),
    }


def _infer_vault_metadata(file_path: Path, vault_root: Path, config: dict) -> tuple[str, str | None]:
    """Extract (category, source_label) from PARA path if under `03_Resources/<Cat>/<Year>/<Source>`."""
    try:
        rel = file_path.relative_to(vault_root)
        parts = rel.parts
        if len(parts) >= 4 and parts[0] == "03_Resources":
            cat = parts[1]
            label = parts[3] if len(parts) >= 5 else None
            return cat, label
    except ValueError:
        pass
    return category_for(file_path, config), None


def _quarantine_status_for_path(file_path: Path, q_root: Path) -> str:
    try:
        rel = file_path.relative_to(q_root)
        bucket = rel.parts[0] if rel.parts else ""
        if bucket == "installers":
            return "installer_quarantined"
        if bucket == "archives":
            return "archive_quarantined"
        if bucket in ("manual", "ml_cache", "docker_scratch"):
            return "quarantined"
    except ValueError:
        pass
    return "duplicate_quarantined"


def rebuild_database(
    config: dict,
    db_path: Path,
    *,
    vault_dirs: list[Path] | None = None,
    verify_hashes: bool = False,
    dry_run: bool = False,
    app_dir: Path | None = None,
) -> dict:
    """Reconstruct SQLite index & provenance from DataVault files + Linux xattrs."""
    t0 = time.monotonic()
    base_app = app_dir or APP_DIR

    vaults: list[Path] = []
    quarantines: list[Path] = []
    if vault_dirs:
        for vd in vault_dirs:
            rv = vd.expanduser().resolve()
            if rv not in vaults:
                vaults.append(rv)
    else:
        for item in config.get("sources", []):
            dest, q_root = resolve_source_targets(item, config, app_dir=base_app)
            if dest not in vaults:
                vaults.append(dest)
            if q_root not in quarantines:
                quarantines.append(q_root)
        default_dest = Path(config.get("destination", "~/DataVault")).expanduser().resolve()
        if default_dest not in vaults:
            vaults.append(default_dest)
        default_q = (base_app / "quarantine").resolve()
        if default_q not in quarantines:
            quarantines.append(default_q)

    # Also include <vault>/.omnivault_quarantine if present when custom vault_dirs passed
    for v in vaults:
        vq = (v / ".omnivault_quarantine").resolve()
        if vq.exists() and vq not in quarantines:
            quarantines.append(vq)

    stats = {
        "dry_run": dry_run,
        "vaults": [str(v) for v in vaults],
        "active_rebuilt": 0,
        "quarantined_rebuilt": 0,
        "xattr_hash_hits": 0,
        "rehashed": 0,
        "provenance_restored": 0,
        "xattr_synced": 0,
    }

    conn = None if dry_run else connect_db(db_path)
    try:
        for vault in vaults:
            if not vault.exists() or not vault.is_dir():
                continue
            for root, dirs, files in os.walk(vault, topdown=True, followlinks=False):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                rp = Path(root)
                if any(rp.resolve() == q or q in rp.resolve().parents for q in quarantines):
                    dirs[:] = []
                    continue
                for fname in files:
                    if fname.startswith(".") or fname.endswith(".omnivault-part"):
                        continue
                    fp = rp / fname
                    if fp.is_symlink():
                        continue
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    if not fp.is_file():
                        continue

                    xattrs = read_provenance_xattrs(fp)
                    digest = xattrs.get("sha256", "")
                    if not verify_hashes and len(digest) == 64:
                        stats["xattr_hash_hits"] += 1
                    else:
                        digest = sha256_file(fp)
                        stats["rehashed"] += 1

                    has_prov = bool(
                        xattrs.get("origin_url") or xattrs.get("referrer") or xattrs.get("tab_title")
                    )
                    if has_prov:
                        stats["provenance_restored"] += 1
                    stats["active_rebuilt"] += 1

                    if dry_run or conn is None:
                        continue

                    cat, label = _infer_vault_metadata(fp, vault, config)
                    mime, _ = mimetypes.guess_type(fp.name)
                    now = datetime.now().isoformat(timespec="seconds")
                    row_id = upsert_active_file(
                        conn,
                        digest=digest,
                        original_path=fp,
                        current_path=fp,
                        size_bytes=st.st_size,
                        mtime=st.st_mtime,
                        mime_type=mime,
                        category=cat,
                        source_label=label or "rebuilt",
                        now=now,
                    )
                    upsert_hash_cache(conn, fp, st.st_size, st.st_mtime, digest)
                    if has_prov or xattrs.get("source_app"):
                        upsert_provenance(
                            conn,
                            target_path=fp,
                            file_id=row_id,
                            origin_url=xattrs.get("origin_url"),
                            referrer=xattrs.get("referrer"),
                            tab_title=xattrs.get("tab_title"),
                            mime_type=mime,
                            file_size=st.st_size,
                            source_app=xattrs.get("source_app"),
                        )
                    written = write_provenance_xattrs(
                        fp,
                        sha256=digest,
                        origin_url=xattrs.get("origin_url"),
                        referrer=xattrs.get("referrer"),
                        tab_title=xattrs.get("tab_title"),
                        source_app=xattrs.get("source_app"),
                        file_id=row_id,
                    )
                    if any(written.values()):
                        stats["xattr_synced"] += 1
                    if stats["active_rebuilt"] % 100 == 0:
                        conn.commit()

        for q_root in quarantines:
            if not q_root.exists() or not q_root.is_dir():
                continue
            for root, dirs, files in os.walk(q_root, topdown=True, followlinks=False):
                rp = Path(root)
                for fname in files:
                    if fname.startswith(".") or fname.endswith(".omnivault-part"):
                        continue
                    fp = rp / fname
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    if not fp.is_file() or fp.is_symlink():
                        continue
                    xattrs = read_provenance_xattrs(fp)
                    digest = xattrs.get("sha256", "")
                    if not verify_hashes and len(digest) == 64:
                        stats["xattr_hash_hits"] += 1
                    else:
                        digest = sha256_file(fp)
                        stats["rehashed"] += 1
                    stats["quarantined_rebuilt"] += 1
                    if dry_run or conn is None:
                        continue

                    q_status = _quarantine_status_for_path(fp, q_root)
                    cat = category_for(fp, config)
                    mime, _ = mimetypes.guess_type(fp.name)
                    now = datetime.now().isoformat(timespec="seconds")
                    conn.execute(
                        "INSERT INTO files(sha256, original_path, current_path, original_filename, "
                        "size_bytes, mtime, mime_type, category, source_label, status, first_seen, last_seen) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'quarantine', ?, ?, ?) "
                        "ON CONFLICT(current_path) DO UPDATE SET status=excluded.status, last_seen=excluded.last_seen",
                        (digest, str(fp), str(fp), fp.name, st.st_size, st.st_mtime, mime, cat, q_status, now, now),
                    )

        if not dry_run and conn is not None:
            record_event(
                conn,
                "db_rebuilt",
                None,
                db_path,
                None,
                f"active={stats['active_rebuilt']}, quarantined={stats['quarantined_rebuilt']}, prov={stats['provenance_restored']}",
            )
            conn.commit()
    finally:
        if conn is not None:
            conn.close()

    stats["elapsed"] = time.monotonic() - t0
    return stats


def recover_interrupted_copies(
    search_dirs: list[Path], *, apply: bool = False
) -> dict:
    """Detect and optionally remove leftover `.omnivault-part` staging files from interrupted copies."""
    found: list[dict] = []
    removed = 0
    reclaimed_bytes = 0

    seen: set[Path] = set()
    for root in search_dirs:
        rr = root.expanduser().resolve()
        if rr in seen or not rr.exists() or not rr.is_dir():
            continue
        seen.add(rr)
        for part_file in rr.rglob("*.omnivault-part"):
            if not part_file.is_file():
                continue
            sz = part_file.stat().st_size
            final_target = part_file.with_name(part_file.name[: -len(".omnivault-part")])
            entry = {
                "part_path": str(part_file),
                "size_bytes": sz,
                "final_exists": final_target.exists(),
                "action": "REMOVED_PART" if apply else "WOULD_REMOVE_PART",
            }
            if apply:
                part_file.unlink(missing_ok=True)
                removed += 1
                reclaimed_bytes += sz
            found.append(entry)

    return {
        "applied": apply,
        "found": len(found),
        "removed": removed,
        "reclaimed_bytes": reclaimed_bytes,
        "items": found,
    }


def benchmark_hashing(
    *, size_mb: int = 64, target_dir: Path | None = None
) -> dict:
    """Measure streaming SHA-256 throughput on a temporary file."""
    base = (target_dir or Path(tempfile.gettempdir())).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    total_bytes = size_mb * 1024 * 1024
    chunk = b"0123456789abcdef" * (64 * 1024)  # 1 MiB

    with tempfile.NamedTemporaryFile(dir=base, prefix="ov_bench_", suffix=".bin") as tf:
        p = Path(tf.name)
        t_write0 = time.monotonic()
        for _ in range(size_mb):
            tf.write(chunk)
        tf.flush()
        os.fsync(tf.fileno())
        write_s = max(1e-6, time.monotonic() - t_write0)

        t_hash0 = time.monotonic()
        digest = sha256_file(p)
        hash_s = max(1e-6, time.monotonic() - t_hash0)

    return {
        "directory": str(base),
        "size_mb": size_mb,
        "size_bytes": total_bytes,
        "sha256": digest,
        "write_s": round(write_s, 3),
        "write_mib_s": round(size_mb / write_s, 2),
        "hash_s": round(hash_s, 3),
        "hash_mib_s": round(size_mb / hash_s, 2),
    }


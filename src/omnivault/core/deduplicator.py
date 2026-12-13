"""Atomic file moves, storage-aware deduplication, scan orchestration, and restore."""
from __future__ import annotations

import errno
import mimetypes
import os
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from omnivault.config import (
    APP_DIR,
    _device_id,
    _existing_ancestor,
    drive_profile,
    pick_preferred_drive,
    resolve_source_targets,
    run_sanity_checks,
)
from omnivault.core.classifier import category_for
from omnivault.core.hasher import get_file_sha256, sha256_file
from omnivault.core.provenance import query_firefox_places
from omnivault.core.scanner import (
    build_destination,
    iter_source_files,
    prune_empty_dirs_in_source,
    safe_destination,
)
from omnivault.core.xattr_manager import read_provenance_xattrs, write_provenance_xattrs
from omnivault.db.repository import (
    find_active_by_sha256,
    find_restore_candidates,
    get_file_by_id,
    get_last_quarantine_source,
    get_provenance_for_path,
    insert_quarantined_duplicate,
    mark_manual_quarantined,
    mark_restored,
    record_event,
    upsert_active_file,
    upsert_hash_cache,
    upsert_provenance,
)


def atomic_move(
    src: Path,
    dst: Path,
    expected_sha256: str,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> None:
    """Instant rename on same filesystem; verified copy+replace across filesystems."""
    replacer = replace_fn or os.replace
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        replacer(src, dst)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise

    temp_target = dst.with_name(dst.name + ".omnivault-part")
    try:
        shutil.copy2(src, temp_target)
        if sha256_file(temp_target) != expected_sha256:
            raise RuntimeError("Cross-filesystem hash verification failed; original source retained")
        replacer(temp_target, dst)
        src.unlink()
    finally:
        temp_target.unlink(missing_ok=True)


def _next_planned_target(target: Path, planned_targets: set[Path] | None) -> Path:
    if planned_targets is None:
        return target
    while target in planned_targets:
        stem, suffix = target.stem, target.suffix
        base, _, idx = stem.rpartition("__")
        if base and idx.isdigit():
            target = target.with_name(f"{base}__{int(idx) + 1}{suffix}")
        else:
            target = target.with_name(f"{stem}__1{suffix}")
    planned_targets.add(target)
    return target


def process_file(
    path: Path,
    source: Path,
    label: str,
    destination: Path,
    quarantine_root: Path,
    config: dict,
    conn: sqlite3.Connection,
    apply: bool,
    seen_by_dest: dict[Path, dict[str, tuple[int | None, str]]],
    seen_global: dict[str, tuple[Path, str]],
    source_cfg: dict | None = None,
    planned_targets: set[Path] | None = None,
    use_cache: bool = True,
    replace_fn: Callable[[Path, Path], None] | None = None,
    cache_stats: dict[str, int] | None = None,
) -> str:
    """Classify, deduplicate, and optionally move or quarantine a single file."""
    try:
        stat = path.stat()
        digest, cache_hit = get_file_sha256(
            path, conn=conn, size_bytes=stat.st_size, mtime=stat.st_mtime, use_cache=use_cache
        )
        if cache_stats is not None:
            key = "hits" if cache_hit else "hashed"
            cache_stats[key] = cache_stats.get(key, 0) + 1

        category = category_for(path, config)
        mime, _ = mimetypes.guess_type(path.name)
        now = datetime.now().isoformat(timespec="seconds")
        dedup_scope = config.get("dedup_scope", "storage_aware")

        dest_seen = seen_by_dest.setdefault(destination, {})
        dest_prefix = str(destination) + os.sep

        db_id: int | None = None
        known_path: str | None = None
        other_drive_hit: tuple[Path, str] | None = None

        for row in find_active_by_sha256(conn, digest):
            cpath = row["current_path"]
            if not Path(cpath).exists():
                continue
            if dedup_scope == "global" or cpath.startswith(dest_prefix):
                db_id = row["id"]
                known_path = cpath
                break
            if other_drive_hit is None:
                other_drive_hit = (_existing_ancestor(Path(cpath)), cpath)

        if not known_path:
            if digest in dest_seen:
                db_id, known_path = dest_seen[digest]
            elif dedup_scope == "global" and digest in seen_global:
                _, known_path = seen_global[digest]
            elif dedup_scope == "storage_aware" and digest in seen_global and other_drive_hit is None:
                other_drive_hit = seen_global[digest]

        if known_path:
            qdir = quarantine_root / "duplicates" / datetime.now().strftime("%Y-%m")
            if not apply:
                return f"DUPLICATE  {path}  -> {qdir / path.name} (same as {known_path})"

            qpath = safe_destination(qdir / path.name)
            atomic_move(path, qpath, digest, replace_fn=replace_fn)
            insert_quarantined_duplicate(
                conn,
                digest=digest,
                original_path=path,
                quarantine_path=qpath,
                size_bytes=stat.st_size,
                mtime=stat.st_mtime,
                mime_type=mime,
                category=category,
                source_label=label,
                duplicate_of=db_id,
                now=now,
            )
            record_event(conn, "duplicate_quarantined", path, qpath, digest, f"Duplicate of {known_path}")
            conn.commit()
            return f"DUPLICATE QUARANTINED  {path}  -> {qpath}"

        target = build_destination(
            path, source, label, destination, config, category, source_cfg=source_cfg
        )
        cross_note = ""
        if dedup_scope == "storage_aware" and other_drive_hit is not None:
            other_dest, other_path = other_drive_hit
            if other_dest != destination:
                pref_dest, reason = pick_preferred_drive(destination, other_dest, config=config)
                cross_note = f" [CROSS-DUP also at {other_path}; keep_pref={pref_dest} ({reason})]"

        if not apply:
            target = _next_planned_target(target, planned_targets)
            dest_seen[digest] = (None, str(target))
            seen_global.setdefault(digest, (destination, str(target)))
            tag = "CROSS-DUP " if cross_note else "MOVE      "
            return f"{tag} {path}  -> {target}{cross_note}"

        target.parent.mkdir(parents=True, exist_ok=True)
        target = safe_destination(target)

        pre_xattr = read_provenance_xattrs(path)
        pre_db = get_provenance_for_path(conn, path)
        prov_url = pre_xattr.get("origin_url") or (pre_db["origin_url"] if pre_db else None)
        prov_ref = pre_xattr.get("referrer") or (pre_db["referrer"] if pre_db else None)
        prov_title = pre_xattr.get("tab_title") or (pre_db["tab_title"] if pre_db else None)
        prov_app = pre_xattr.get("source_app") or (pre_db["source_app"] if pre_db else None)
        prov_cmd = pre_db["cmdline"] if pre_db else None
        if not prov_url:
            ff = query_firefox_places(path)
            if ff:
                prov_url = ff["origin_url"]
                prov_title = prov_title or ff.get("tab_title")
                prov_app = prov_app or ff.get("source_app")

        atomic_move(path, target, digest, replace_fn=replace_fn)

        row_id = upsert_active_file(
            conn,
            digest=digest,
            original_path=path,
            current_path=target,
            size_bytes=stat.st_size,
            mtime=stat.st_mtime,
            mime_type=mime,
            category=category,
            source_label=label,
            now=now,
        )
        write_provenance_xattrs(
            target,
            sha256=digest,
            origin_url=prov_url,
            referrer=prov_ref,
            tab_title=prov_title,
            source_app=prov_app,
            file_id=row_id,
        )
        if prov_url or prov_ref or prov_title or prov_app or prov_cmd:
            upsert_provenance(
                conn,
                target_path=target,
                file_id=row_id,
                origin_url=prov_url,
                referrer=prov_ref,
                tab_title=prov_title,
                mime_type=mime,
                file_size=stat.st_size,
                source_app=prov_app,
                cmdline=prov_cmd,
            )
        if use_cache:
            upsert_hash_cache(conn, target, stat.st_size, stat.st_mtime, digest)
        record_event(conn, "moved", path, target, digest, category + cross_note)
        conn.commit()
        dest_seen[digest] = (row_id, str(target))
        seen_global.setdefault(digest, (destination, str(target)))
        tag = "CROSS-DUP " if cross_note else "MOVED     "
        return f"{tag} {path}  -> {target}{cross_note}"

    except Exception as exc:
        conn.rollback()
        if apply:
            record_event(conn, "error", path, None, None, repr(exc))
            conn.commit()
        return f"ERROR      {path}: {exc}"


def run_scan(
    config: dict,
    conn: sqlite3.Connection,
    db_path: Path,
    *,
    apply: bool = False,
    source_filter: str | None = None,
    use_cache: bool = True,
    app_dir: Path | None = None,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> dict:
    """Execute a full or filtered scan across configured sources."""
    t0 = time.monotonic()
    base_app = app_dir or APP_DIR
    default_destination = Path(config["destination"]).expanduser().resolve()
    all_sources = config["sources"]
    all_source_paths = {Path(s["path"]).expanduser().resolve() for s in all_sources}
    excluded_dest_roots = {
        p for item in all_sources for p in resolve_source_targets(item, config, app_dir=base_app)
    }
    excluded_dest_roots.add(default_destination)
    excluded_dest_roots.add((base_app / "quarantine").resolve())

    sources = all_sources
    if source_filter:
        wanted = Path(source_filter).expanduser().resolve()
        sources = [s for s in all_sources if Path(s["path"]).expanduser().resolve() == wanted]
        if not sources:
            raise ValueError("--source must match a configured path in config.json")

    print("OmniVault Hybrid MVP")
    print(f"Mode:        {'APPLY' if apply else 'DRY-RUN (no files moved)'}")
    print(f"DedupScope:  {config.get('dedup_scope', 'storage_aware')}")
    print(f"Cache:       {'enabled' if use_cache else 'disabled'}")
    print(f"DefaultDest: {default_destination}")

    seen_dests: set[Path] = set()
    for item in sources:
        d, _ = resolve_source_targets(item, config, app_dir=base_app)
        if d not in seen_dests:
            seen_dests.add(d)
            prof = drive_profile(d)
            print(
                f"DriveInfo:   {d} -> {prof['media']}:{prof['device']} "
                f"({prof['free_bytes'] / (1024**3):.1f} GiB free / {prof['free_pct']:.1f}%)"
            )
    for warn in run_sanity_checks(config, sources, apply, app_dir=base_app):
        print(f"SANITY WARN  {warn}")
    print("-" * 80)

    counts = {"MOVE": 0, "DUPLICATE": 0, "CROSS-DUP": 0, "ERROR": 0, "SKIP": 0}
    pruned_dirs = 0
    cache_stats = {"hits": 0, "hashed": 0}
    seen_by_dest: dict[Path, dict[str, tuple[int | None, str]]] = {}
    seen_global: dict[str, tuple[Path, str]] = {}
    planned_targets: set[Path] = set()

    for item in sources:
        source = Path(item["path"]).expanduser().resolve()
        label = item.get("label", source.name)
        destination, quarantine_root = resolve_source_targets(item, config, app_dir=base_app)
        if not source.exists() or not source.is_dir():
            print(f"SKIP       Invalid directory: {source}")
            counts["SKIP"] += 1
            continue

        nested_sources = {
            p for p in all_source_paths if p != source and source in p.parents
        }
        walk_exclusions = excluded_dest_roots | nested_sources

        print(f"\nScanning: {source} ({label}) -> {destination} [quarantine: {quarantine_root}]")
        for idx, file_path in enumerate(iter_source_files(source, config, walk_exclusions), 1):
            result = process_file(
                file_path, source, label, destination, quarantine_root,
                config, conn, apply, seen_by_dest, seen_global,
                source_cfg=item, planned_targets=planned_targets,
                use_cache=use_cache, replace_fn=replace_fn, cache_stats=cache_stats,
            )
            print(result)
            if result.startswith("MOVE"):
                counts["MOVE"] += 1
            elif result.startswith("CROSS-DUP"):
                counts["CROSS-DUP"] += 1
            elif result.startswith("DUPLICATE"):
                counts["DUPLICATE"] += 1
            elif result.startswith("ERROR"):
                counts["ERROR"] += 1
            if not apply and use_cache and idx % 100 == 0:
                conn.commit()

        if apply and config.get("prune_empty_dirs", True):
            pruned, _ = prune_empty_dirs_in_source(
                source, config, walk_exclusions, apply=True
            )
            pruned_dirs += len(pruned)

    if use_cache:
        conn.commit()
    elapsed = time.monotonic() - t0
    print("\nSummary:", ", ".join(f"{k}={v}" for k, v in counts.items()))
    if apply and pruned_dirs:
        print(f"Pruned empty dirs: {pruned_dirs}")
    print(f"Cache stats: hits={cache_stats['hits']}, hashed={cache_stats['hashed']}, elapsed={elapsed:.3f}s")
    print(f"Index database: {db_path}")
    return {"counts": counts, "cache": cache_stats, "pruned_dirs": pruned_dirs, "elapsed": elapsed}


def prune_configured_sources(
    config: dict,
    *,
    apply: bool = False,
    source_filter: str | None = None,
    app_dir: Path | None = None,
) -> dict:
    """Preview or remove empty non-protected subdirectories across configured sources."""
    base_app = app_dir or APP_DIR
    all_sources = config.get("sources", [])
    all_source_paths = {Path(s["path"]).expanduser().resolve() for s in all_sources}
    excluded_dest_roots = {
        p for item in all_sources for p in resolve_source_targets(item, config, app_dir=base_app)
    }
    excluded_dest_roots.add(Path(config["destination"]).expanduser().resolve())
    excluded_dest_roots.add((base_app / "quarantine").resolve())

    sources = all_sources
    if source_filter:
        wanted = Path(source_filter).expanduser().resolve()
        sources = [s for s in all_sources if Path(s["path"]).expanduser().resolve() == wanted]
        if not sources:
            raise ValueError("--source must match a configured path in config.json")

    by_source: dict[str, int] = {}
    removed: list[str] = []
    errors: list[tuple[str, str]] = []

    for item in sources:
        source = Path(item["path"]).expanduser().resolve()
        if not source.exists() or not source.is_dir():
            continue
        nested_sources = {
            p for p in all_source_paths if p != source and source in p.parents
        }
        walk_exclusions = excluded_dest_roots | nested_sources
        pruned, errs = prune_empty_dirs_in_source(
            source, config, walk_exclusions, apply=apply
        )
        if pruned:
            by_source[str(source)] = len(pruned)
            removed.extend(str(p) for p in pruned)
        for ep, msg in errs:
            errors.append((str(ep), msg))

    return {
        "applied": apply,
        "count": len(removed),
        "by_source": by_source,
        "items": removed,
        "errors": errors,
    }


def verify_vault(
    config: dict,
    conn: sqlite3.Connection,
    *,
    use_cache: bool = True,
    app_dir: Path | None = None,
) -> dict:
    """Re-verify configured DataVault roots using incremental (path, size, mtime) caching."""
    t0 = time.monotonic()
    base_app = app_dir or APP_DIR
    vaults: list[Path] = []
    for item in config.get("sources", []):
        dest, _ = resolve_source_targets(item, config, app_dir=base_app)
        if dest not in vaults:
            vaults.append(dest)
    default_dest = Path(config["destination"]).expanduser().resolve()
    if default_dest not in vaults:
        vaults.append(default_dest)

    stats = {"checked": 0, "hits": 0, "hashed": 0, "missing_vault": 0}
    for vault in vaults:
        if not vault.exists():
            stats["missing_vault"] += 1
            continue
        for root, dirs, files in os.walk(vault, topdown=True, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rp = Path(root)
            for fname in files:
                if fname.startswith("."):
                    continue
                fp = rp / fname
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if not fp.is_file():
                    continue
                _, hit = get_file_sha256(
                    fp, conn=conn, size_bytes=st.st_size, mtime=st.st_mtime, use_cache=use_cache
                )
                stats["checked"] += 1
                if hit:
                    stats["hits"] += 1
                else:
                    stats["hashed"] += 1
                    if use_cache and stats["hashed"] % 100 == 0:
                        conn.commit()

    if use_cache:
        conn.commit()
    stats["elapsed"] = time.monotonic() - t0
    return stats


def restore_quarantined_file(
    conn: sqlite3.Connection,
    target: str,
    *,
    restore_to: Path | None = None,
    apply: bool = False,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> list[str]:
    """Restore a quarantined duplicate back to its original location (dry-run by default)."""
    candidates = find_restore_candidates(conn, target)
    if not candidates:
        raise LookupError(f"No quarantined duplicate matching {target!r}")
    if len(candidates) > 1 and not target.isdigit():
        lines = [f"Multiple quarantined matches for {target!r}; pass numeric ID:"]
        for row in candidates:
            lines.append(f"  id={row['id']}  {row['current_path']}  (from {row['original_path']})")
        raise ValueError("\n".join(lines))

    row = candidates[0]
    q_path = Path(row["current_path"])
    if not q_path.exists():
        raise FileNotFoundError(f"Quarantined file missing on disk: {q_path}")

    if restore_to:
        desired = restore_to.expanduser().resolve()
    elif row["status"] in ("quarantined", "installer_quarantined", "archive_quarantined"):
        prev_src = get_last_quarantine_source(conn, row["id"], row["sha256"])
        desired = Path(prev_src) if prev_src else Path(row["original_path"])
    else:
        desired = Path(row["original_path"])
    dst = safe_destination(desired)
    if not apply:
        return [f"RESTORE    id={row['id']}  {q_path}  -> {dst}"]

    atomic_move(q_path, dst, row["sha256"], replace_fn=replace_fn)
    now = datetime.now().isoformat(timespec="seconds")
    mark_restored(
        conn,
        file_id=row["id"],
        quarantine_path=q_path,
        restored_path=dst,
        sha256=row["sha256"],
        now=now,
    )
    return [f"RESTORED   id={row['id']}  {q_path}  -> {dst}"]


def quarantine_active_file(
    conn: sqlite3.Connection,
    config: dict,
    file_id: int,
    *,
    apply: bool = False,
    app_dir: Path | None = None,
    replace_fn: Callable[[Path, Path], None] | None = None,
) -> dict:
    """Safely move an active file into same-filesystem manual quarantine (dry-run by default)."""
    row = get_file_by_id(conn, file_id)
    if not row:
        raise LookupError(f"No file found with id={file_id}")
    if row["status"] != "active":
        raise ValueError(f"File id={file_id} is not active (status={row['status']})")

    src = Path(row["current_path"])
    if not src.exists():
        raise FileNotFoundError(f"File missing on disk: {src}")

    base_app = app_dir or APP_DIR
    src_dev = _device_id(src)
    quarantine_root: Path | None = None
    for item in config.get("sources", []):
        dest, q_root = resolve_source_targets(item, config, app_dir=base_app)
        if _device_id(dest) == src_dev:
            quarantine_root = q_root
            break
    if quarantine_root is None:
        if _device_id(base_app) == src_dev:
            quarantine_root = (base_app / "quarantine").resolve()
        else:
            quarantine_root = (src.parent / ".omnivault_quarantine").resolve()

    qdir = quarantine_root / "manual" / datetime.now().strftime("%Y-%m")
    qpath = safe_destination(qdir / src.name)
    if not apply:
        return {
            "applied": False,
            "file_id": file_id,
            "source_path": str(src),
            "destination_path": str(qpath),
        }

    atomic_move(src, qpath, row["sha256"], replace_fn=replace_fn)
    now = datetime.now().isoformat(timespec="seconds")
    mark_manual_quarantined(
        conn,
        file_id=file_id,
        source_path=src,
        quarantine_path=qpath,
        sha256=row["sha256"],
        now=now,
    )
    return {
        "applied": True,
        "file_id": file_id,
        "source_path": str(src),
        "destination_path": str(qpath),
    }


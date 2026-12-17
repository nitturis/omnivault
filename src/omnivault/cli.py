"""Unified `ov` CLI for OmniVault Phase 2."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from omnivault.bridge.install_manifest import (
    DEFAULT_CHROME_EXT_ID,
    FIREFOX_EXT_ID,
    install_native_manifests,
)
from omnivault.bridge.native_host import serve_stdio
from omnivault.config import (
    APP_DIR,
    DEFAULT_CONFIG,
    drive_profile,
    load_config,
    rank_destinations,
    resolve_source_targets,
    run_sanity_checks,
)
from omnivault.core.archive_inspector import audit_archives
from omnivault.core.deduplicator import (
    prune_configured_sources,
    restore_quarantined_file,
    run_scan,
    verify_vault,
)
from omnivault.core.indexer import index_active_files
from omnivault.core.knn_index import get_knn_meta, rebuild_knn_index
from omnivault.core.lifecycle import run_cleanup
from omnivault.core.locking import ScanLockError, acquire_scan_lock
from omnivault.core.onboarder import run_onboard
from omnivault.core.provenance import (
    backfill_vault_xattrs,
    capture_provenance,
    query_firefox_places,
)
from omnivault.core.recovery import (
    backup_database,
    benchmark_hashing,
    rebuild_database,
    recover_interrupted_copies,
)
from omnivault.core.semantic import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_HOST,
    check_ollama_health,
    embed_indexed_files,
    find_near_duplicates,
    resolve_ai_categories,
    semantic_search,
    suggest_ai_tags,
    sync_ai_and_fts_index,
)
from omnivault.core.topic_graph import build_topic_graph
from omnivault.core.xattr_manager import read_provenance_xattrs
from omnivault.db.repository import (
    accept_ai_suggestion,
    add_file_tag,
    connect_db,
    get_file_by_id,
    get_provenance_for_file,
    get_provenance_for_path,
    get_status_summary,
    list_ai_suggestions,
    list_duplicates,
    remove_file_tag,
    search_files,
    search_fts,
    search_regex,
)
from omnivault.systemd_mgr import install_user_units
from omnivault.ui.notifier import notify_scan_summary
from omnivault.ui.web import serve_ui
from omnivault.watchers.docker_watcher import (
    audit_docker_scratch_mounts,
    audit_ml_caches,
    get_cache_status,
)
from omnivault.watchers.fs_watcher import watch_sources


def _fmt_bytes(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024
    return f"{num_bytes} B"


def _add_common_flags(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to config.json")
    sub.add_argument("--db", type=Path, default=None, help="Path to omnivault.db")


def _resolve_db_path(args: argparse.Namespace) -> Path:
    return args.db.expanduser().resolve() if args.db else (APP_DIR / "omnivault.db")


def _cmd_init(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    conn.close()
    default_dest = Path(config["destination"]).expanduser().resolve()
    print(f"Config:      {args.config}")
    print(f"Destination: {default_dest}")
    print(f"Database:    {db_path}")
    print("Initialized. Review config.json before running `ov scan --apply`.")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    lock_path = db_path.parent / "omnivault.lock"

    def _execute() -> int:
        conn = connect_db(db_path)
        try:
            if args.vault:
                stats = verify_vault(config, conn, use_cache=not args.no_cache)
                print(
                    f"Vault index check: checked={stats['checked']}, "
                    f"cache_hits={stats['hits']}, hashed={stats['hashed']}, "
                    f"missing_vault={stats['missing_vault']}, elapsed={stats['elapsed']:.3f}s"
                )
                return 0
            try:
                res = run_scan(
                    config,
                    conn,
                    db_path,
                    apply=args.apply,
                    source_filter=args.source,
                    use_cache=not args.no_cache,
                )
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            if not args.no_notify:
                notify_scan_summary(res["counts"], apply=args.apply)
            return 0
        finally:
            conn.close()

    if args.apply and not args.no_lock:
        try:
            with acquire_scan_lock(lock_path, blocking=False):
                return _execute()
        except ScanLockError as exc:
            print(f"Skipped: {exc}", file=sys.stderr)
            return 3
    return _execute()


def _cmd_status(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        summary = get_status_summary(conn)
        warns = run_sanity_checks(config, config["sources"], apply=False)
    finally:
        conn.close()

    print(f"Config:      {args.config}")
    print(f"Database:    {db_path}")
    print(f"DedupScope:  {config.get('dedup_scope', 'storage_aware')}")
    print(f"HashCache:   {summary['cache_entries']} entries")
    print(f"FTS5Indexed: {summary['fts_indexed']} files")
    print(f"ErrorEvents: {summary['error_events']}")
    print(f"SanityWarns: {len(warns)}")
    for w in warns:
        print(f"  WARN: {w}")

    print("\nFiles by Status:")
    if not summary["by_status"]:
        print("  (no indexed files)")
    for row in summary["by_status"]:
        print(f"  {row['status']:24s} {row['cnt']:6d}  ({_fmt_bytes(row['bytes'])})")

    if summary["recent_events"]:
        print("\nRecent Events:")
        for ev in summary["recent_events"][:5]:
            print(
                f"  {ev['event_time']}  {ev['event_type']:22s}  "
                f"{ev['source_path'] or ''} -> {ev['destination_path'] or ''}"
            )
    return 0


def _cmd_find(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        if args.semantic:
            res = semantic_search(
                conn,
                args.semantic,
                model=args.embed_model,
                host=args.ollama_host,
                category=args.category,
                limit=args.limit,
                min_score=args.min_score,
            )
            if not res["available"]:
                print(
                    f"Notice: Ollama unavailable ({res.get('error', 'offline')}); "
                    "use `ov find --text` or filename search instead."
                )
                return 0
            items = res["items"]
            if not items:
                print(f"No semantic matches found (embedded_files={res['embedded_count']}).")
                return 0
            for item in items:
                print(
                    f"[{item['id']}] sim={item['similarity']:.3f} [AI suggestion] "
                    f"{item['category']:14s} {_fmt_bytes(item['size_bytes']):>10s}  {item['current_path']}"
                )
            print(f"\nMatches shown: {len(items)}")
            return 0

        if args.regex:
            raw_pat = args.regex if isinstance(args.regex, str) else (args.text or args.query or "")
            rx_res = search_regex(
                conn,
                raw_pat,
                category=args.category,
                ext=args.ext,
                date_filter=args.date,
                source_label=args.source,
                tag=args.tag,
                status=args.status,
                limit=args.limit,
            )
            if rx_res.get("error"):
                print(f"Error: invalid regex ({rx_res['error']})", file=sys.stderr)
                return 2
            seen: dict[int, dict] = {}
            for r in rx_res["fts_items"] + rx_res["meta_items"]:
                fid = int(r["id"])
                if fid not in seen:
                    seen[fid] = dict(r)
            rows = sorted(
                seen.values(),
                key=lambda x: (float(x.get("_regex_score") or 0.0), float(x.get("mtime") or 0.0), int(x["id"])),
                reverse=True,
            )[: args.limit]
        elif args.text:
            rows = search_fts(
                conn,
                args.text,
                phrase=args.phrase,
                category=args.category,
                ext=args.ext,
                date_filter=args.date,
                source_label=args.source,
                tag=args.tag,
                status=args.status,
                limit=args.limit,
            )
        else:
            rows = search_files(
                conn,
                query=args.query,
                category=args.category,
                ext=args.ext,
                date_filter=args.date,
                sha256_prefix=args.hash,
                source_label=args.source,
                tag=args.tag,
                status=args.status,
                limit=args.limit,
            )
    finally:
        conn.close()

    if not rows:
        print("No matching files found.")
        return 0

    for row in rows:
        print(
            f"[{row['id']}] {row['status']:10s} {row['category']:14s} "
            f"{_fmt_bytes(row['size_bytes']):>10s}  {row['sha256'][:12]}  {row['current_path']}"
        )
        if (args.text or args.regex) and "snippet" in row.keys() and row["snippet"]:
            print(f"    snippet: {row['snippet']}")
    print(f"\nMatches shown: {len(rows)}")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        stats = index_active_files(
            conn,
            category=args.category,
            ext=args.ext,
            source_label=args.source,
            limit=args.limit,
            reindex=args.reindex,
        )
    finally:
        conn.close()

    print(
        f"FTS5 Index: scanned={stats['scanned']}, indexed={stats['indexed']}, "
        f"skipped_cached={stats['skipped_cached']}, skipped_unsupported={stats['skipped_unsupported']}, "
        f"skipped_missing={stats['skipped_missing']}, errors={stats['errors']}, "
        f"elapsed={stats['elapsed']:.3f}s"
    )
    return 0


def _cmd_tag(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        if args.remove:
            tags = remove_file_tag(conn, args.file_id, args.tag)
        else:
            tags = add_file_tag(conn, args.file_id, args.tag)
    except (LookupError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    print(f"File id={args.file_id} tags: {tags}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    conn.close()
    try:
        serve_ui(
            db_path,
            config,
            host=args.host,
            port=args.port,
            open_browser=not args.no_open,
            allow_lan=args.lan,
            read_only=args.read_only,
            auth_token=args.token,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    try:
        watch_sources(
            config,
            db_path,
            apply=args.apply,
            source_filter=args.source,
            interval_s=args.interval,
            debounce_s=args.debounce,
            backend=args.backend,
            notify=not args.no_notify,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_service(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    lock_path = db_path.parent / "omnivault.lock"
    if args.action == "status":
        subprocess.run(
            [
                "systemctl",
                "--user",
                "status",
                "omnivault.timer",
                "omnivault.service",
                "omnivault-ui.service",
                "omnivault-watch.service",
                "omnivault-index.timer",
                "omnivault-index.service",
                "--no-pager",
            ],
            check=False,
        )
        subprocess.run(
            ["journalctl", "--user", "-u", "omnivault.service", "-n", "15", "--no-pager"],
            check=False,
        )
        return 0

    res = install_user_units(
        config_path=args.config.expanduser().resolve(),
        db_path=db_path,
        lock_path=lock_path,
        unit_dir=args.unit_dir,
        apply_scan=not args.dry_run_scan,
        write_files=args.apply,
        enable_timer=args.enable,
        include_ui=args.with_ui,
        ui_port=args.ui_port,
        ui_lan=args.lan,
        ui_read_only=args.read_only,
        ui_token=args.token,
        include_watch=args.with_watch,
        include_index=args.with_index,
        index_limit=args.index_limit,
    )
    if not res["written"]:
        print(f"--- {res['service_path']} (preview) ---\n{res['service']}")
        print(f"--- {res['timer_path']} (preview) ---\n{res['timer']}")
        if res.get("ui_service"):
            print(f"--- {res['ui_service_path']} (preview) ---\n{res['ui_service']}")
        if res.get("watch_service"):
            print(f"--- {res['watch_service_path']} (preview) ---\n{res['watch_service']}")
        if res.get("index_service"):
            print(f"--- {res['index_service_path']} (preview) ---\n{res['index_service']}")
            print(f"--- {res['index_timer_path']} (preview) ---\n{res['index_timer']}")
        print("Dry-run only. Pass --apply to write units (and --enable to start services).")
    else:
        print(f"Wrote: {res['service_path']}")
        print(f"Wrote: {res['timer_path']}")
        if res.get("ui_service_path"):
            print(f"Wrote: {res['ui_service_path']}")
        if res.get("watch_service_path"):
            print(f"Wrote: {res['watch_service_path']}")
        if res.get("index_service_path"):
            print(f"Wrote: {res['index_service_path']}")
            print(f"Wrote: {res['index_timer_path']}")
        print(f"Timer enabled: {res['enabled']} ({', '.join(res.get('enabled_units', [])) or 'none'})")
    return 0


def _cmd_duplicates(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        if args.semantic:
            pairs = find_near_duplicates(
                conn, threshold=args.threshold, limit=args.limit
            )
            print(f"Near-Duplicate AI Suggestions (threshold={args.threshold:.2f}): {len(pairs)}")
            for p in pairs:
                print(
                    f"  [AI SUGGESTION sim={p['similarity']:.3f}] "
                    f"id={p['file_a_id']} {p['file_a_path']}  <~>  "
                    f"id={p['file_b_id']} {p['file_b_path']}"
                )
            return 0
        data = list_duplicates(conn, status_filter=args.status, limit=args.limit)
    finally:
        conn.close()

    dups = data["duplicates"]
    multi = data["multi_copy_active"]
    print(f"Duplicate Records ({args.status}): {len(dups)}")
    for r in dups:
        canon = r["canonical_path"] or f"id={r['duplicate_of']}"
        print(
            f"  [{r['id']}] {r['status']:21s} {_fmt_bytes(r['size_bytes']):>10s}  "
            f"{r['current_path']}  (of: {canon})"
        )

    print(f"\nMulti-Copy Active Hashes (e.g. cross-drive): {len(multi)}")
    for g in multi:
        print(
            f"  {g['sha256'][:12]}  copies={g['copies']}  {_fmt_bytes(g['file_bytes']):>10s}  "
            f"{g['paths']}"
        )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        lines = restore_quarantined_file(
            conn,
            args.target,
            restore_to=args.to,
            apply=args.apply,
        )
    except (LookupError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    for line in lines:
        print(line)
    if not args.apply:
        print("Dry-run only. Pass --apply to execute restore.")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        summary = get_status_summary(conn)
    finally:
        conn.close()

    print("OmniVault Storage & Inventory Report")
    print("-" * 80)

    seen_dests: set[Path] = set()
    for item in config.get("sources", []):
        dest, q_root = resolve_source_targets(item, config)
        if dest not in seen_dests:
            seen_dests.add(dest)
            prof = drive_profile(dest)
            used_pct = 100.0 - prof["free_pct"]
            print(
                f"Drive {dest} -> {prof['media']}:{prof['device']} | "
                f"free={_fmt_bytes(prof['free_bytes'])} / {_fmt_bytes(prof['total_bytes'])} "
                f"({used_pct:.1f}% used) | quarantine={q_root}"
            )

    print("\nActive Storage by Category:")
    for row in summary["by_category"]:
        print(f"  {row['category']:16s} {row['cnt']:6d} files  {_fmt_bytes(row['bytes']):>10s}")

    print("\nInventory by Source & Status:")
    for row in summary["by_source"]:
        print(
            f"  {str(row['source_label']):18s} {row['status']:22s} "
            f"{row['cnt']:6d} files  {_fmt_bytes(row['bytes']):>10s}"
        )
    return 0


def _cmd_provenance(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        if args.sync_xattr:
            stats = backfill_vault_xattrs(conn, limit=args.limit)
            print(
                f"xattr sync: checked={stats['checked']}, updated={stats['updated']}, "
                f"missing={stats['missing']}, unsupported={stats['unsupported']}"
            )
            return 0

        if not args.target:
            print("Error: target path or file_id required unless --sync-xattr is set", file=sys.stderr)
            return 2

        file_id: int | None = None
        sha256: str | None = None
        if args.target.isdigit():
            row = get_file_by_id(conn, int(args.target))
            if not row:
                print(f"Error: no file found with id={args.target}", file=sys.stderr)
                return 1
            file_id = int(row["id"])
            sha256 = row["sha256"]
            target_path = Path(row["current_path"])
        else:
            target_path = Path(args.target).expanduser().resolve()

        if args.url or args.referrer or args.title or args.source_app or args.cmdline:
            res = capture_provenance(
                conn,
                target_path,
                file_id=file_id,
                origin_url=args.url,
                referrer=args.referrer,
                tab_title=args.title,
                source_app=args.source_app,
                cmdline=args.cmdline,
                sha256=sha256,
                write_xattr=True,
            )
            print(f"Provenance saved for {target_path}:")
            print(f"  origin_url:    {res['origin_url']}")
            print(f"  tab_title:     {res['tab_title']}")
            print(f"  source_app:    {res['source_app']}")
            print(f"  xattr_written: {res['xattr_written']}")
            return 0

        db_prov = (
            get_provenance_for_file(conn, file_id, target_path)
            if file_id is not None
            else get_provenance_for_path(conn, target_path)
        )
        xattrs = read_provenance_xattrs(target_path) if target_path.exists() else {}
        ff_prov = query_firefox_places(target_path) if target_path.exists() else None
        print(f"Path:  {target_path}")
        print(f"SQLite provenance: {dict(db_prov) if db_prov else None}")
        print(f"Linux xattr tags:  {xattrs or None}")
        print(f"Firefox places:    {ff_prov}")
        return 0
    finally:
        conn.close()


def _cmd_bridge(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    if args.action == "serve":
        return serve_stdio(db_path)

    launcher_path = args.launcher or (db_path.parent / "omnivault-native-host")
    res = install_native_manifests(
        db_path=db_path,
        launcher_path=launcher_path,
        chrome_ext_id=args.chrome_id,
        firefox_ext_id=args.firefox_id,
        write_files=args.apply,
    )
    if not res["written"]:
        print(f"--- Launcher preview ({res['launcher_path']}) ---")
        print(res["launcher_script"].rstrip())
        for browser, info in res["targets"].items():
            print(f"--- {browser}: {info['path']} ---")
        print("Dry-run only. Pass --apply to write Native Messaging manifests.")
    else:
        print(f"Wrote launcher: {res['launcher_path']}")
        for browser, info in res["targets"].items():
            print(f"Wrote {browser}: {info['path']}")
    return 0


def _cmd_archives(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    search_dirs = [Path(d).expanduser().resolve() for d in args.dir] if args.dir else [
        Path(s["path"]).expanduser().resolve()
        for s in config.get("sources", [])
        if Path(s["path"]).expanduser().exists()
    ]
    conn = connect_db(db_path)
    try:
        report = audit_archives(
            conn,
            search_dirs=search_dirs,
            limit=args.limit,
            link_provenance=args.link_provenance,
        )
    finally:
        conn.close()

    print(f"Archives audited: {len(report['archives'])} (errors={report['errors']})")
    for item in report["archives"]:
        ext_info = f" -> {item['extracted_dir']}" if item["extracted_dir"] else ""
        print(
            f"  [{item['file_id']}] {item['classification']:20s} "
            f"({item['matched_members']}/{item['total_members']} matched, "
            f"mod={item['modified_members']}, miss={item['missing_members']}) "
            f"{item['archive_path']}{ext_info}"
        )
    if report["orphans"]:
        print(f"\nOrphan extracted directories ({len(report['orphans'])}):")
        for orp in report["orphans"][: args.limit or 25]:
            print(f"  {orp['classification']:20s} {orp['directory']}")
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    search_dirs = [Path(d).expanduser().resolve() for d in args.dir] if args.dir else [
        Path(s["path"]).expanduser().resolve()
        for s in config.get("sources", [])
        if Path(s["path"]).expanduser().exists()
    ]
    approve = bool(args.approve and not args.dry_run)
    conn = connect_db(db_path)
    try:
        res = run_cleanup(
            conn,
            config,
            ttl_days=args.ttl_days,
            approve=approve,
            search_dirs=search_dirs,
            limit=args.limit,
        )
    finally:
        conn.close()

    mode = "APPROVED (EXECUTED)" if res["approved"] else "DRY-RUN (no files moved)"
    print(f"OmniVault Lifecycle Clean — {mode} | TTL={res['ttl_days']}d")
    for act in res["actions"]:
        kind = act["action"]
        if "quarantine_path" in act:
            print(
                f"  {kind:28s} [{act['file_id']}] ({act['age_days']}d, {act['classification']}) "
                f"{act['path']} -> {act['quarantine_path']} | runbook={act['runbook_path']}"
            )
        else:
            print(
                f"  {kind:28s} [{act['file_id']}] ({act['age_days']}d, {act['classification']}) "
                f"{act['path']}"
            )
    c = res["counts"]
    print(
        "\nSummary: "
        f"installers={c['quarantined_installers']}, archives={c['quarantined_archives']}, "
        f"flagged_review={c['flagged_review']}, runbooks_written={c['runbooks_written']}, "
        f"skipped_young={c['skipped_young']}"
    )
    if not res["approved"]:
        print("Dry-run only. Pass --approve to generate RUNBOOK.md and quarantine eligible items.")
    return 0


def _cmd_ai(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    conn = connect_db(db_path)
    try:
        if args.ai_action == "status":
            health = check_ollama_health(args.host)
            emb_n = conn.execute("SELECT COUNT(*) FROM file_embeddings").fetchone()[0]
            sugg_n = conn.execute("SELECT COUNT(*) FROM ai_suggestions WHERE status='suggested'").fetchone()[0]
            kmeta = get_knn_meta(conn)
            print(f"Ollama available: {health['available']} ({health['host']})")
            if health["available"]:
                print(f"Models:           {', '.join(health['models'])}")
            else:
                print(f"Reason:           {health.get('error')}")
            print(f"Embeddings:       {emb_n} files")
            print(
                f"k-NN Graph Index: backend={kmeta.get('backend', 'unbuilt')}, "
                f"edges={kmeta.get('edge_count', '0')}, "
                f"updated={kmeta.get('updated_at', 'never')}"
            )
            print(f"AI suggestions:   {sugg_n} pending review")
            return 0

        if args.ai_action == "knn":
            top_k = int(args.limit) if args.limit else 12
            min_sim = float(args.threshold) if args.threshold is not None else 0.50
            kres = rebuild_knn_index(
                conn, top_k=top_k, min_sim=min_sim, force=bool(args.force)
            )
            print(
                f"k-NN Index: rebuilt={kres['rebuilt']}, backend={kres['backend']}, "
                f"nodes={kres['nodes']}, edges={kres['edges']}, dims={kres['dims']}, "
                f"elapsed={kres['elapsed_ms']:.1f}ms"
            )
            return 0

        if args.ai_action == "embed":
            cfg = load_config(args.config) if (args.config and args.config.exists()) else None
            cats = resolve_ai_categories(
                cfg, category=args.category, all_categories=args.all_categories
            )
            stats = embed_indexed_files(
                conn,
                model=args.model or DEFAULT_EMBED_MODEL,
                host=args.host,
                category=args.category,
                categories=cats,
                include_all_categories=args.all_categories,
                limit=args.limit,
                reembed=args.reembed,
            )
            if stats["embedded"] > 0:
                rebuild_knn_index(conn)
            if not stats["available"]:
                print(f"Ollama unavailable ({stats.get('error')}); skipping embeddings gracefully.")
                return 0
            print(
                f"Embeddings ({stats['model']} categories={stats.get('categories')}): "
                f"scanned={stats['scanned']}, embedded={stats['embedded']}, "
                f"skipped_cached={stats['skipped_cached']}, sqlite_vec={stats['sqlite_vec']}, "
                f"errors={stats['errors']}, elapsed={stats['elapsed']:.3f}s"
            )
            return 0

        if args.ai_action == "sync":
            cfg = load_config(args.config) if (args.config and args.config.exists()) else None
            res = sync_ai_and_fts_index(
                conn,
                cfg,
                category=args.category,
                all_categories=args.all_categories,
                limit=args.limit,
                model=args.model or DEFAULT_EMBED_MODEL,
                host=args.host,
            )
            fts = res["fts"]
            emb = res["embeddings"]
            knn = res.get("knn") or {}
            print(
                f"Index Sync: missing_purged={res['missing_removed']}, "
                f"inactive_cleanup={res['inactive_cleanup']}, "
                f"fts(indexed={fts['indexed']}, cached={fts['skipped_cached']}), "
                f"embeddings(avail={emb['available']}, scanned={emb['scanned']}, "
                f"embedded={emb['embedded']}, cached={emb['skipped_cached']}), "
                f"knn(backend={knn.get('backend', 'none')}, edges={knn.get('edges', 0)})"
            )
            return 0

        if args.ai_action == "tag":
            cfg = load_config(args.config) if (args.config and args.config.exists()) else None
            cats = resolve_ai_categories(
                cfg, category=args.category, all_categories=args.all_categories
            )
            res = suggest_ai_tags(
                conn,
                file_id=args.file_id,
                category=args.category,
                categories=cats,
                include_all_categories=args.all_categories,
                limit=args.limit or 5,
                model=args.model or DEFAULT_CHAT_MODEL,
                host=args.host,
            )
            if not res["available"]:
                print(f"Ollama unavailable ({res.get('error')}); core functions unaffected.")
                return 0
            for item in res["suggestions"]:
                print(
                    f"  [AI SUGGESTION] id={item['file_id']} {item['filename']} -> "
                    f"tags={item['tags_suggested']} para={item['para_suggested']} "
                    f"(conf={item['confidence']:.2f}, ids={item['suggestion_ids']})"
                )
            return 0

        if args.ai_action == "suggestions":
            rows = list_ai_suggestions(conn, file_id=args.file_id, limit=args.limit or 50)
            if not rows:
                print("No AI suggestions recorded.")
                return 0
            for r in rows:
                print(
                    f"  [id={r['id']} {r['status']}] file={r['file_id']} ({r['original_filename']}) "
                    f"{r['suggestion_type']}={r['value']} (model={r['model']}, conf={r['confidence']})"
                )
            return 0

        if args.ai_action == "accept":
            if args.suggestion_id is None:
                print("Error: --id / suggestion_id required for accept", file=sys.stderr)
                return 2
            try:
                accepted = accept_ai_suggestion(conn, args.suggestion_id)
            except LookupError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(f"Accepted AI suggestion: {accepted}")
            return 0

        if args.ai_action == "duplicates":
            thr = 0.92 if args.threshold is None else float(args.threshold)
            pairs = find_near_duplicates(
                conn, threshold=thr, category=args.category, limit=args.limit or 25
            )
            print(f"Near-Duplicate AI Suggestions (threshold={thr:.2f}): {len(pairs)}")
            for p in pairs:
                print(
                    f"  [AI SUGGESTION sim={p['similarity']:.3f}] "
                    f"id={p['file_a_id']} {p['file_a_path']}  <~>  "
                    f"id={p['file_b_id']} {p['file_b_path']}"
                )
            return 0

        if args.ai_action == "topics":
            thr = 0.82 if args.threshold is None else float(args.threshold)
            q_str = args.query
            graph = build_topic_graph(
                conn,
                query=q_str,
                threshold=thr,
                min_cluster_size=args.min_size,
                category=args.category,
                max_components=args.limit or 30,
                ollama_host=args.host,
            )
            lbl_hdr = f"query={q_str!r}, " if q_str else ""
            print(
                f"Topic Connected Components ({lbl_hdr}threshold={thr:.2f}): "
                f"topics={graph['component_count']}, clustered={graph['clustered_files']}/"
                f"{graph['total_embedded']}, singletons={graph['singletons_count']}"
            )
            def _print_tree(node: dict, indent: str = "    ") -> None:
                sim = f"[{int(round(node['edge_weight'] * 100))}%] " if node.get("edge_weight") is not None else "[hub] "
                print(f"{indent}{sim}{node['filename']} (id={node['id']})")
                for ch in node.get("children", [])[:12]:
                    _print_tree(ch, indent + "  ")

            for c in graph["components"]:
                print(
                    f"  Topic #{c['component_id']}: {c['label']} "
                    f"(files={c['size']}, avg_sim={c['avg_similarity']:.3f}, cats={c['categories']})"
                )
                if args.tree:
                    _print_tree(c["tree"])
            return 0
    finally:
        conn.close()
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)
    if args.cache_action == "status":
        info = get_cache_status(config)
        print("ML Cache Environment:")
        for k, v in info["env"].items():
            print(f"  {k:20s}: {v or '<unset>'}")
        print("\nCache Directories:")
        for d in info["directories"]:
            print(f"  {d['path']:52s} {d['files']:6d} files  {_fmt_bytes(d['bytes']):>10s}")
        return 0

    conn = connect_db(db_path)
    try:
        if args.cache_action == "dedup":
            dirs = [Path(d) for d in args.dir] if args.dir else None
            res = audit_ml_caches(
                conn,
                config,
                search_dirs=dirs,
                min_bytes=args.min_bytes,
                apply=args.apply,
                mode=args.mode,
            )
            mode_lbl = "APPLY" if res["applied"] else "DRY-RUN (no files modified)"
            print(f"ML Weight Deduplication — {mode_lbl} (mode={res['mode']})")
            print(
                f"Scanned: {res['scanned']} weight files | "
                f"Duplicates: {res['duplicate_actions']} | "
                f"Reclaimable: {_fmt_bytes(res['reclaimable_bytes'])} | "
                f"Reclaimed: {_fmt_bytes(res['reclaimed_bytes'])}"
            )
            for act in res["actions"][: args.limit or 25]:
                print(
                    f"  {act['action']:24s} {_fmt_bytes(act['size_bytes']):>10s}  "
                    f"{act['duplicate']} == {act['canonical']}"
                )
            return 0

        # docker scratch audit
        sdirs = [Path(d) for d in args.scratch_dir] if args.scratch_dir else None
        res = audit_docker_scratch_mounts(
            conn,
            config,
            scratch_dirs=sdirs,
            ttl_days=args.ttl_days,
            approve=args.approve,
        )
        mode_lbl = "APPROVED" if res["approved"] else "DRY-RUN (no files moved)"
        print(f"Docker Scratch Mount Audit — {mode_lbl} | TTL={res['ttl_days']}d")
        print(f"Docker available: {res['docker_available']}" + (f" ({res['docker_error']})" if res.get("docker_error") else ""))
        print(f"Audited dirs:     {res['audited_dirs']}")
        print(
            f"Orphan files:     {res['orphan_count']} ({_fmt_bytes(res['orphan_bytes'])}) | "
            f"Quarantined: {res['quarantined']}"
        )
        for item in res["findings"][: args.limit or 25]:
            print(
                f"  {item['action']:26s} ({item['age_days']}d, {_fmt_bytes(item['size_bytes'])}) "
                f"{item['path']}"
            )
        return 0
    finally:
        conn.close()


def _cmd_db(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    db_path = _resolve_db_path(args)

    if args.db_action == "backup":
        try:
            res = backup_database(db_path, out_path=args.out)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            f"SQLite Backup: {res['backup_path']} ({_fmt_bytes(res['size_bytes'])}, "
            f"integrity={res['integrity']}, records={res['file_records']})"
        )
        return 0

    if args.db_action == "rebuild":
        vdirs = [Path(d) for d in args.vault] if args.vault else None
        res = rebuild_database(
            config,
            db_path,
            vault_dirs=vdirs,
            verify_hashes=args.verify_hashes,
            dry_run=args.dry_run,
        )
        mode_lbl = "DRY-RUN" if res["dry_run"] else "REBUILT"
        print(
            f"DB Rebuild ({mode_lbl}): active={res['active_rebuilt']}, "
            f"quarantined={res['quarantined_rebuilt']}, "
            f"xattr_hash_hits={res['xattr_hash_hits']}, rehashed={res['rehashed']}, "
            f"provenance_restored={res['provenance_restored']}, elapsed={res['elapsed']:.3f}s"
        )
        return 0

    if args.db_action == "recover":
        sdirs = [Path(d) for d in args.dir] if args.dir else [
            resolve_source_targets(item, config)[0] for item in config.get("sources", [])
        ]
        res = recover_interrupted_copies(sdirs, apply=args.apply)
        mode_lbl = "APPLIED" if res["applied"] else "DRY-RUN"
        print(
            f"Interrupted-Copy Recovery ({mode_lbl}): "
            f"found={res['found']}, removed={res['removed']}, "
            f"reclaimed={_fmt_bytes(res['reclaimed_bytes'])}"
        )
        for item in res["items"]:
            print(
                f"  {item['action']:18s} {_fmt_bytes(item['size_bytes']):>10s}  "
                f"{item['part_path']} (final_exists={item['final_exists']})"
            )
        return 0

    if args.db_action == "drives":
        dests = [
            resolve_source_targets(item, config)[0] for item in config.get("sources", [])
        ]
        dests.append(Path(config["destination"]).expanduser().resolve())
        ranked = rank_destinations(dests, config)
        print("Destination Drive Placement Ranking:")
        for idx, d in enumerate(ranked, 1):
            print(
                f"  #{idx} {d['destination']} -> {d['media']}:{d['device']} "
                f"(tier={d['effective_tier']}, healthy={d['healthy']}, "
                f"free={_fmt_bytes(d['free_bytes'])} / {d['free_pct']:.1f}%)"
            )
        return 0

    # benchmark
    res = benchmark_hashing(size_mb=args.size_mb, target_dir=Path(args.dir[0]) if args.dir else None)
    print(
        f"Benchmark ({res['size_mb']} MiB at {res['directory']}): "
        f"write={res['write_mib_s']} MiB/s ({res['write_s']}s), "
        f"sha256={res['hash_mib_s']} MiB/s ({res['hash_s']}s)"
    )
    return 0


def _cmd_onboard(args: argparse.Namespace) -> int:
    db_path = _resolve_db_path(args)
    extra_roots = [Path(p) for p in args.extra_root] if args.extra_root else None
    res = run_onboard(
        config_path=args.config,
        db_path=db_path,
        home_dir=args.home,
        extra_roots=extra_roots,
        rc_path=args.rc,
        unit_dir=args.unit_dir,
        apply=args.apply,
        force_config=args.force,
        enable_services=args.enable,
        install_hook=not args.no_hook,
        install_bridge=args.bridge,
        with_ui=not args.no_ui,
        ui_port=args.ui_port,
        ui_lan=args.lan,
        ui_read_only=args.read_only,
        ui_token=args.token,
        with_watch=args.with_watch,
        with_index=not args.no_index,
        index_limit=args.index_limit,
    )

    mode = "APPLIED" if res["applied"] else "DRY-RUN"
    plan = res["plan"]
    env = res["environment"]
    print(f"OmniVault Full-Disk Onboarding ({mode}):")
    print(f"  Config target : {res['config_path']} ({res['config_status']})")
    print(f"  Database      : {res['db_path']}")
    print(f"  ML Cache Rec. : {plan['recommended_ml_cache']}")

    print("\nDiscovered Writable Drives & DataVaults:")
    for idx, d in enumerate(plan["drives"], 1):
        print(
            f"  #{idx} {d['destination']} (mount={d['mount_root']}, "
            f"{d['media']}:{d['device']}, healthy={d['healthy']}, "
            f"free={_fmt_bytes(d['free_bytes'])} / {d['free_pct']:.1f}%)"
        )

    print(f"\nDiscovered Intake Sources ({len(plan['sources_detail'])}):")
    for s in plan["sources_detail"]:
        print(f"  + [{s['label']}] {s['path']} -> {s['destination']}")

    print(f"\nAuto-Protected Roots ({len(plan['protected_detail'])}):")
    for p in plan["protected_detail"]:
        print(f"  ! {p['path']} ({p['reason']})")

    print("\nEnvironment Readiness:")
    print(
        f"  Python={env['python_version']} | systemd-user={env['systemctl_user_ok']} "
        f"| flock={bool(env['flock_bin'])} | PDF(fitz)={env['pdf_extractor_fitz']} "
        f"| Ollama={env['ollama_available']} ({len(env['ollama_models'])} models)"
    )
    if res["shell_hook"]:
        sh = res["shell_hook"]
        print(f"  Shell Hook    : {sh['hook_path']} -> {sh['rc_path']} (applied={sh['applied']})")
    sd = res["systemd"]
    print(
        f"  Systemd Units : written={sd['written']}, enabled={sd['enabled']} "
        f"({', '.join(sd.get('enabled_units', [])) or 'preview'})"
    )
    if res["bridge"]:
        print(f"  Browser Bridge: written={res['bridge']['written']}")

    if not res["applied"]:
        print("\nRun with `--apply` (plus optional `--enable --lan --with-watch`) to provision.")
    else:
        print("\nProvisioning complete! Next: `ov scan` (dry-run) -> `ov scan --apply` -> `ov index`.")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    try:
        res = prune_configured_sources(
            config, apply=args.apply, source_filter=args.source
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    mode = "APPLIED" if res["applied"] else "DRY-RUN"
    action_lbl = "PRUNED_DIR" if res["applied"] else "WOULD_PRUNE"
    print(f"Empty Directory Prune ({mode}): {res['count']} folder(s)")
    for src, cnt in sorted(res["by_source"].items()):
        print(f"  {src}: {cnt}")
    shown = res["items"] if args.limit is None else res["items"][: args.limit]
    for p in shown:
        print(f"  {action_lbl}  {p}")
    if args.limit is not None and res["count"] > args.limit:
        print(f"  ... and {res['count'] - args.limit} more (omit --limit to list all)")
    if res["errors"]:
        print(f"Skipped/Errors ({len(res['errors'])}):")
        for ep, msg in res["errors"][:10]:
            print(f"  ERROR  {ep}: {msg}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ov", description="OmniVault local file organizer CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_init = subparsers.add_parser("init", help="Create starter config and SQLite database")
    _add_common_flags(p_init)
    p_init.set_defaults(func=_cmd_init)

    p_scan = subparsers.add_parser("scan", help="Scan configured sources (dry-run by default)")
    _add_common_flags(p_scan)
    p_scan.add_argument("--apply", action="store_true", help="Execute moves/quarantine")
    p_scan.add_argument("--source", help="Process only this configured source path")
    p_scan.add_argument("--no-cache", action="store_true", help="Disable incremental SHA-256 cache")
    p_scan.add_argument("--vault", action="store_true", help="Verify/warm cache across DataVault destinations")
    p_scan.add_argument("--no-lock", action="store_true", help="Skip flock overlap guard")
    p_scan.add_argument("--no-notify", action="store_true", help="Suppress desktop notify-send alerts")
    p_scan.set_defaults(func=_cmd_scan)

    p_status = subparsers.add_parser("status", help="Show database counts, cache, and config health")
    _add_common_flags(p_status)
    p_status.set_defaults(func=_cmd_status)

    p_find = subparsers.add_parser("find", help="Search indexed files by name, category, date, or hash")
    _add_common_flags(p_find)
    p_find.add_argument("query", nargs="?", default=None, help="Substring match on filename or path")
    p_find.add_argument("--text", help="Full-text search inside indexed PDFs, DOCX, Markdown, and code")
    p_find.add_argument("--semantic", help="Semantic vector search via local Ollama embeddings")
    p_find.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    p_find.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST, help="Ollama base URL")
    p_find.add_argument("--min-score", type=float, default=0.15, help="Min cosine similarity for --semantic")
    p_find.add_argument("--phrase", action="store_true", help="Require exact phrase order for --text")
    p_find.add_argument("-E", "--regex", default=None, help="Regular expression search across filenames, paths, tags, and FTS content")
    p_find.add_argument("--category", help="Filter by category (e.g. Documents, Datasets)")
    p_find.add_argument("--ext", help="Filter by extension (e.g. .pdf or parquet)")
    p_find.add_argument("--date", help="Filter by year/month/date prefix (e.g. 2025 or 2026-12)")
    p_find.add_argument("--hash", help="Filter by SHA-256 prefix")
    p_find.add_argument("--source", help="Filter by source_label")
    p_find.add_argument("--tag", help="Filter by user tag")
    p_find.add_argument("--status", default="active", help="Status filter (active, duplicate_quarantined, quarantined, duplicate_purged, all)")
    p_find.add_argument("--limit", type=int, default=50, help="Max results to return")
    p_find.set_defaults(func=_cmd_find)

    p_index = subparsers.add_parser("index", help="Index PDF, DOCX, Markdown, and code content into SQLite FTS5")
    _add_common_flags(p_index)
    p_index.add_argument("--category", help="Index only this category (e.g. Documents)")
    p_index.add_argument("--ext", help="Index only this extension (e.g. .pdf)")
    p_index.add_argument("--source", help="Index only this source_label")
    p_index.add_argument("--limit", type=int, default=None, help="Max active files to inspect")
    p_index.add_argument("--reindex", action="store_true", help="Force re-extraction even when unchanged")
    p_index.set_defaults(func=_cmd_index)

    p_tag = subparsers.add_parser("tag", help="Add or remove a tag on an indexed file")
    _add_common_flags(p_tag)
    p_tag.add_argument("file_id", type=int, help="Numeric file id")
    p_tag.add_argument("tag", help="Tag name")
    p_tag.add_argument("--remove", action="store_true", help="Remove tag instead of adding")
    p_tag.set_defaults(func=_cmd_tag)

    p_ui = subparsers.add_parser("ui", help="Start responsive web search explorer (localhost or local network)")
    _add_common_flags(p_ui)
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use --lan for 0.0.0.0)")
    p_ui.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    p_ui.add_argument("--lan", "--allow-lan", dest="lan", action="store_true", help="Expose explorer on local network (binds 0.0.0.0 unless --host is set)")
    p_ui.add_argument("--read-only", action="store_true", help="Disable tag/quarantine/open/reveal mutations (recommended for shared LAN)")
    p_ui.add_argument("--token", default=None, help="Optional access token required from clients")
    p_ui.add_argument("--no-open", action="store_true", help="Do not launch browser automatically")
    p_ui.set_defaults(func=_cmd_ui)

    p_watch = subparsers.add_parser("watch", help="Watch intake folders in real time (dry-run by default)")
    _add_common_flags(p_watch)
    p_watch.add_argument("--apply", action="store_true", help="Execute moves/quarantine on settled files")
    p_watch.add_argument("--source", help="Watch only this configured source path")
    p_watch.add_argument("--interval", type=float, default=5.0, help="Poll interval seconds (default: 5)")
    p_watch.add_argument("--debounce", type=float, default=10.0, help="Settle debounce seconds (default: 10)")
    p_watch.add_argument("--backend", choices=["auto", "watchdog", "poll"], default="auto")
    p_watch.add_argument("--no-notify", action="store_true", help="Suppress desktop notify-send alerts")
    p_watch.set_defaults(func=_cmd_watch)

    p_svc = subparsers.add_parser("service", help="Manage user-level systemd timer/service")
    _add_common_flags(p_svc)
    p_svc.add_argument("action", choices=["install", "status"], help="Install/preview units or inspect systemd status")
    p_svc.add_argument("--apply", action="store_true", help="Write unit files to ~/.config/systemd/user/")
    p_svc.add_argument("--enable", action="store_true", help="Run daemon-reload and enable --now units")
    p_svc.add_argument("--dry-run-scan", action="store_true", help="Generate service without --apply on scan")
    p_svc.add_argument("--unit-dir", type=Path, default=None, help="Override systemd user unit directory")
    p_svc.add_argument("--with-ui", action="store_true", help="Also generate/install omnivault-ui.service")
    p_svc.add_argument("--ui-port", type=int, default=8765, help="Port for omnivault-ui.service")
    p_svc.add_argument("--lan", action="store_true", help="Serve omnivault-ui.service on local network")
    p_svc.add_argument("--read-only", action="store_true", help="Serve omnivault-ui.service in read-only mode")
    p_svc.add_argument("--token", default=None, help="Optional access token for omnivault-ui.service")
    p_svc.add_argument("--with-watch", action="store_true", help="Also generate/install omnivault-watch.service")
    p_svc.add_argument("--with-index", action="store_true", help="Also generate/install hourly omnivault-index.timer")
    p_svc.add_argument("--index-limit", type=int, default=250, help="Max files per hourly omnivault-index sync")
    p_svc.set_defaults(func=_cmd_service)

    p_onb = subparsers.add_parser("onboard", help="Discover disks/folders on any Linux PC and provision OmniVault")
    _add_common_flags(p_onb)
    p_onb.add_argument("--home", type=Path, default=None, help="Override home directory to scan (default: ~)")
    p_onb.add_argument("--extra-root", action="append", default=[], help="Additional disk/mount path to discover (repeatable)")
    p_onb.add_argument("--rc", type=Path, default=None, help="Shell rc file to update (default: ~/.bashrc)")
    p_onb.add_argument("--unit-dir", type=Path, default=None, help="Override systemd user unit directory")
    p_onb.add_argument("--apply", action="store_true", help="Write config, DB, vault dirs, hook, and systemd units")
    p_onb.add_argument("--force", action="store_true", help="Overwrite existing config.json (creates timestamped backup)")
    p_onb.add_argument("--enable", action="store_true", help="Enable and start installed systemd units immediately")
    p_onb.add_argument("--no-hook", action="store_true", help="Skip installing shell ML cache / provenance hook")
    p_onb.add_argument("--bridge", action="store_true", help="Also install browser Native Messaging bridge manifests")
    p_onb.add_argument("--no-ui", action="store_true", help="Skip omnivault-ui.service")
    p_onb.add_argument("--ui-port", type=int, default=8765, help="Port for omnivault-ui.service")
    p_onb.add_argument("--lan", action="store_true", help="Configure omnivault-ui.service for local network access")
    p_onb.add_argument("--read-only", action="store_true", help="Configure omnivault-ui.service in read-only mode")
    p_onb.add_argument("--token", default=None, help="Optional access token for omnivault-ui.service")
    p_onb.add_argument("--with-watch", action="store_true", help="Include real-time omnivault-watch.service")
    p_onb.add_argument("--no-index", action="store_true", help="Skip hourly omnivault-index.timer")
    p_onb.add_argument("--index-limit", type=int, default=250, help="Max files per hourly omnivault-index sync")
    p_onb.set_defaults(func=_cmd_onboard)

    p_dups = subparsers.add_parser("duplicates", help="Inspect quarantined/purged and cross-drive duplicates")
    _add_common_flags(p_dups)
    p_dups.add_argument("--status", choices=["all", "quarantined", "purged"], default="all")
    p_dups.add_argument("--semantic", action="store_true", help="Show near-duplicate AI suggestions")
    p_dups.add_argument("--threshold", type=float, default=0.92, help="Min cosine similarity for --semantic")
    p_dups.add_argument("--limit", type=int, default=50)
    p_dups.set_defaults(func=_cmd_duplicates)

    p_restore = subparsers.add_parser("restore", help="Restore a quarantined duplicate (dry-run by default)")
    _add_common_flags(p_restore)
    p_restore.add_argument("target", help="Numeric file id, path, or filename")
    p_restore.add_argument("--to", type=Path, default=None, help="Optional alternate restore path")
    p_restore.add_argument("--apply", action="store_true", help="Execute restore move")
    p_restore.set_defaults(func=_cmd_restore)

    p_report = subparsers.add_parser("report", help="Generate storage and category report")
    _add_common_flags(p_report)
    p_report.add_argument("--storage", action="store_true", help="Show drive and storage breakdown")
    p_report.set_defaults(func=_cmd_report)

    p_prov = subparsers.add_parser("provenance", help="Inspect, attach, or sync file provenance and xattrs")
    _add_common_flags(p_prov)
    p_prov.add_argument("target", nargs="?", default=None, help="File path or numeric file id")
    p_prov.add_argument("--url", help="Origin URL to record")
    p_prov.add_argument("--referrer", help="Referrer URL to record")
    p_prov.add_argument("--title", help="Browser tab or page title")
    p_prov.add_argument("--source-app", help="Source application (e.g. curl, wget, browser)")
    p_prov.add_argument("--cmdline", help="Invoking command line")
    p_prov.add_argument("--sync-xattr", action="store_true", help="Mirror DB sha256/provenance to xattrs on active files")
    p_prov.add_argument("--limit", type=int, default=None, help="Max files for --sync-xattr")
    p_prov.set_defaults(func=_cmd_provenance)

    p_bridge = subparsers.add_parser("bridge", help="Manage or run browser Native Messaging host")
    _add_common_flags(p_bridge)
    p_bridge.add_argument("action", choices=["install", "serve"], help="Install manifests or run stdio host")
    p_bridge.add_argument("--apply", action="store_true", help="Write Native Messaging host manifests")
    p_bridge.add_argument("--chrome-id", default=DEFAULT_CHROME_EXT_ID, help="Chrome extension ID")
    p_bridge.add_argument("--firefox-id", default=FIREFOX_EXT_ID, help="Firefox extension ID")
    p_bridge.add_argument("--launcher", type=Path, default=None, help="Override launcher script path")
    p_bridge.set_defaults(func=_cmd_bridge)

    p_arch = subparsers.add_parser("archives", help="Inspect .zip/.tar.* archives against extracted directories")
    _add_common_flags(p_arch)
    p_arch.add_argument("--dir", action="append", default=[], help="Extracted directory search root (repeatable)")
    p_arch.add_argument("--limit", type=int, default=None, help="Max archives to inspect")
    p_arch.add_argument("--link-provenance", action="store_true", help="Copy exact_match archive provenance to extracted files")
    p_arch.set_defaults(func=_cmd_archives)

    p_clean = subparsers.add_parser("clean", help="TTL lifecycle cleanup for installers & exact_match archives")
    _add_common_flags(p_clean)
    p_clean.add_argument("--ttl-days", type=int, default=None, help="Override review TTL in days (default: 14)")
    p_clean.add_argument("--dir", action="append", default=[], help="Extracted directory search root (repeatable)")
    p_clean.add_argument("--limit", type=int, default=None, help="Max artifacts to inspect")
    p_clean.add_argument("--dry-run", action="store_true", help="Preview cleanup actions (default)")
    p_clean.add_argument("--approve", action="store_true", help="Write RUNBOOK.md and quarantine eligible items")
    p_clean.set_defaults(func=_cmd_clean)

    p_ai = subparsers.add_parser("ai", help="Optional local Ollama embeddings, semantic duplicates, and AI tag suggestions")
    _add_common_flags(p_ai)
    p_ai.add_argument("ai_action", choices=["status", "embed", "sync", "knn", "tag", "suggestions", "accept", "duplicates", "topics"])
    p_ai.add_argument("suggestion_id", nargs="?", type=int, default=None, help="Suggestion ID for `accept`")
    p_ai.add_argument("--host", default=DEFAULT_OLLAMA_HOST, help="Ollama host URL")
    p_ai.add_argument("--model", default=None, help="Ollama model (defaults: nomic-embed-text for embed, llama3.2 for tag)")
    p_ai.add_argument("--category", help="Filter by category")
    p_ai.add_argument("--all-categories", action="store_true", help="Include non-document categories (Images/Videos/etc.) in embed/tag/sync")
    p_ai.add_argument("--file-id", type=int, default=None, help="Target file_id for `tag` or `suggestions`")
    p_ai.add_argument("--limit", type=int, default=None, help="Max files/results")
    p_ai.add_argument("--reembed", action="store_true", help="Force re-embedding even when unchanged")
    p_ai.add_argument("--force", action="store_true", help="Force rebuild for `ai knn`")
    p_ai.add_argument("--threshold", type=float, default=None, help="Similarity threshold (0.92 for duplicates, 0.82 for topics)")
    p_ai.add_argument("--min-size", type=int, default=2, help="Min cluster size for `topics` (default: 2)")
    p_ai.add_argument("--tree", action="store_true", help="Print spanning tree per topic in `ai topics`")
    p_ai.add_argument("-q", "--query", default=None, help="Search key(s) driving `ai topics` subgraph")
    p_ai.set_defaults(func=_cmd_ai)

    p_cache = subparsers.add_parser("cache", help="Govern centralized ML caches and Docker scratch mounts")
    _add_common_flags(p_cache)
    p_cache.add_argument("cache_action", choices=["status", "dedup", "docker"])
    p_cache.add_argument("--dir", action="append", default=[], help="Directory to scan for ML weight dedup (repeatable)")
    p_cache.add_argument("--scratch-dir", action="append", default=[], help="Configured Docker scratch mount to audit (repeatable)")
    p_cache.add_argument("--min-bytes", type=int, default=1024 * 1024, help="Min weight file size in bytes (default: 1 MiB)")
    p_cache.add_argument("--mode", choices=["hardlink", "quarantine"], default="hardlink", help="Deduplication strategy")
    p_cache.add_argument("--apply", action="store_true", help="Execute ML weight deduplication")
    p_cache.add_argument("--ttl-days", type=int, default=14, help="Orphan scratch age TTL in days")
    p_cache.add_argument("--approve", action="store_true", help="Quarantine stale orphan scratch files")
    p_cache.add_argument("--limit", type=int, default=25, help="Max findings to display")
    p_cache.set_defaults(func=_cmd_cache)

    p_db = subparsers.add_parser("db", help="Database backup, rebuild from DataVault+xattr, recovery, and benchmarks")
    _add_common_flags(p_db)
    p_db.add_argument("db_action", choices=["backup", "rebuild", "recover", "drives", "benchmark"])
    p_db.add_argument("--out", type=Path, default=None, help="Output path for `backup`")
    p_db.add_argument("--vault", action="append", default=[], help="Vault directory for `rebuild` (repeatable)")
    p_db.add_argument("--dir", action="append", default=[], help="Directory for `recover` or `benchmark`")
    p_db.add_argument("--verify-hashes", action="store_true", help="Recompute SHA-256 instead of trusting xattr during rebuild")
    p_db.add_argument("--dry-run", action="store_true", help="Preview rebuild without writing DB")
    p_db.add_argument("--apply", action="store_true", help="Remove stale .omnivault-part staging files in `recover`")
    p_db.add_argument("--size-mb", type=int, default=64, help="Payload size in MiB for `benchmark`")
    p_db.set_defaults(func=_cmd_db)

    p_prune = subparsers.add_parser("prune", help="Remove empty non-protected subdirectories in sources (dry-run by default)")
    _add_common_flags(p_prune)
    p_prune.add_argument("--apply", action="store_true", help="Actually delete empty source subdirectories")
    p_prune.add_argument("--source", default=None, help="Limit pruning to one configured source path")
    p_prune.add_argument("--limit", type=int, default=50, help="Max paths to print (default: 50)")
    p_prune.set_defaults(func=_cmd_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


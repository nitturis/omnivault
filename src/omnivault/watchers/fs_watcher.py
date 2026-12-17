"""Debounced real-time intake watcher supporting optional `watchdog` and stdlib polling."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from omnivault.config import APP_DIR, resolve_source_targets
from omnivault.core.deduplicator import run_scan
from omnivault.core.locking import ScanLockError, acquire_scan_lock
from omnivault.core.scanner import iter_source_files
from omnivault.core.semantic import sync_ai_and_fts_index
from omnivault.db.repository import connect_db
from omnivault.ui.notifier import notify_scan_summary


def _snapshot_eligible(
    sources: list[dict], config: dict, excluded_dest_roots: set[Path]
) -> dict[Path, tuple[int, int]]:
    """Capture (size, mtime_ns) of settled, non-protected files across watched sources."""
    all_source_paths = {Path(s["path"]).expanduser().resolve() for s in config["sources"]}
    snap: dict[Path, tuple[int, int]] = {}
    for item in sources:
        source = Path(item["path"]).expanduser().resolve()
        if not source.exists() or not source.is_dir():
            continue
        nested = {p for p in all_source_paths if p != source and source in p.parents}
        for fp in iter_source_files(source, config, excluded_dest_roots | nested):
            try:
                st = fp.stat()
                snap[fp] = (st.st_size, st.st_mtime_ns)
            except OSError:
                continue
    return snap


def watch_sources(
    config: dict,
    db_path: Path,
    *,
    apply: bool = False,
    source_filter: str | None = None,
    interval_s: float = 5.0,
    debounce_s: float = 5.0,
    backend: str = "auto",
    notify: bool = True,
    max_cycles: int | None = None,
    stop_event: threading.Event | None = None,
    app_dir: Path | None = None,
) -> dict:
    """Watch intake sources and trigger debounced, flock-guarded scans."""
    base_app = app_dir or APP_DIR
    all_sources = config["sources"]
    sources = all_sources
    if source_filter:
        wanted = Path(source_filter).expanduser().resolve()
        sources = [s for s in all_sources if Path(s["path"]).expanduser().resolve() == wanted]
        if not sources:
            raise ValueError("--source must match a configured path in config.json")

    excluded_dest_roots = {
        p for item in all_sources for p in resolve_source_targets(item, config, app_dir=base_app)
    }
    excluded_dest_roots.add(Path(config["destination"]).expanduser().resolve())
    excluded_dest_roots.add((base_app / "quarantine").resolve())

    use_watchdog = False
    if backend == "watchdog":
        import watchdog  # noqa: F401
        use_watchdog = True
    elif backend == "auto":
        try:
            import watchdog  # noqa: F401
            use_watchdog = True
        except ImportError:
            use_watchdog = False

    observer = None
    dirty_event = threading.Event()
    if use_watchdog:
        from watchdog.events import FileSystemEventHandler  # type: ignore
        from watchdog.observers import Observer  # type: ignore

        class _Handler(FileSystemEventHandler):
            def on_any_event(self, event) -> None:  # noqa: ARG002
                dirty_event.set()

        observer = Observer()
        handler = _Handler()
        for item in sources:
            sp = Path(item["path"]).expanduser().resolve()
            if sp.exists() and sp.is_dir():
                observer.schedule(handler, str(sp), recursive=True)
        observer.start()

    print(
        f"OmniVault Watcher started (mode={'APPLY' if apply else 'DRY-RUN'}, "
        f"backend={'watchdog' if use_watchdog else 'poll'}, "
        f"interval={interval_s}s, debounce={debounce_s}s)"
    )

    stats = {"cycles": 0, "scans": 0, "lock_skips": 0, "notified": 0}
    last_snap: dict[Path, tuple[int, int]] = {}
    last_full_rescan = time.monotonic()
    fallback_rescan_s = 300.0
    pending_since: float | None = None
    lock_path = base_app / "omnivault.lock"

    try:
        while True:
            if stop_event and stop_event.is_set():
                break
            if max_cycles is not None and stats["cycles"] >= max_cycles:
                break

            stats["cycles"] += 1
            now = time.monotonic()
            need_snap = (
                not use_watchdog
                or stats["cycles"] == 1
                or dirty_event.is_set()
                or pending_since is not None
                or (now - last_full_rescan) >= fallback_rescan_s
            )
            if need_snap:
                snap = _snapshot_eligible(sources, config, excluded_dest_roots)
                if not use_watchdog or (now - last_full_rescan) >= fallback_rescan_s:
                    last_full_rescan = now

                if snap and (snap != last_snap or dirty_event.is_set()):
                    dirty_event.clear()
                    if pending_since is None or snap != last_snap:
                        pending_since = now
                    last_snap = snap
                elif dirty_event.is_set():
                    dirty_event.clear()

            if pending_since is not None and (now - pending_since) >= debounce_s:
                try:
                    with acquire_scan_lock(lock_path, blocking=False):
                        conn = connect_db(db_path)
                        try:
                            res = run_scan(
                                config,
                                conn,
                                db_path,
                                apply=apply,
                                source_filter=source_filter,
                                use_cache=True,
                                app_dir=base_app,
                            )
                            if apply and config.get("auto_index_on_watch", True) and (
                                res["counts"]["MOVE"] > 0
                                or res["counts"]["CROSS-DUP"] > 0
                                or res["counts"]["DUPLICATE"] > 0
                            ):
                                try:
                                    sync_ai_and_fts_index(
                                        conn,
                                        config,
                                        limit=25,
                                        reconcile_missing=False,
                                    )
                                except Exception:
                                    pass
                        finally:
                            conn.close()
                        stats["scans"] += 1
                        if notify and notify_scan_summary(res["counts"], apply=apply):
                            stats["notified"] += 1
                        pending_since = None
                        last_snap = _snapshot_eligible(sources, config, excluded_dest_roots)
                except ScanLockError:
                    stats["lock_skips"] += 1

            if max_cycles is not None and stats["cycles"] >= max_cycles:
                break
            if stop_event:
                if stop_event.wait(interval_s):
                    break
            else:
                time.sleep(interval_s)
    except KeyboardInterrupt:
        print("\nStopping OmniVault Watcher.")
    finally:
        if observer is not None:
            observer.stop()
            observer.join(timeout=2)

    return stats


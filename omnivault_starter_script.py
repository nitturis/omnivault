#!/usr/bin/env python3
"""Backwards-compatible Phase 1 entrypoint delegating to `src/omnivault/`."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from omnivault.config import (  # noqa: E402
    APP_DIR,
    DEFAULT_CONFIG,
    DEFAULT_CONFIG_DATA,
    drive_profile,
    load_config,
    pick_preferred_drive,
    resolve_source_targets,
    run_sanity_checks as _run_sanity_checks,
)
from omnivault.core import deduplicator as _dedup  # noqa: E402
from omnivault.core.classifier import CATEGORY_BY_EXT, category_for  # noqa: E402
from omnivault.core.hasher import sha256_file  # noqa: E402
from omnivault.core.scanner import (  # noqa: E402
    build_destination,
    is_protected_path,
    iter_source_files,
    safe_destination,
)
from omnivault.db.repository import connect_db, record_event  # noqa: E402


def run_sanity_checks(config: dict, sources: list[dict], apply: bool) -> list[str]:
    return _run_sanity_checks(config, sources, apply, app_dir=APP_DIR)


def atomic_move(src: Path, dst: Path, expected_sha256: str) -> None:
    _dedup.atomic_move(src, dst, expected_sha256, replace_fn=os.replace)


def process_file(*args, **kwargs) -> str:
    kwargs.setdefault("replace_fn", os.replace)
    return _dedup.process_file(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniVault Hybrid local file organizer")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--apply", action="store_true", help="Execute moves/quarantine. Default is dry-run.")
    parser.add_argument("--source", help="Process only this configured source path")
    parser.add_argument("--init", action="store_true", help="Create starter config and SQLite database")
    parser.add_argument("--no-cache", action="store_true", help="Disable incremental SHA-256 cache")
    args = parser.parse_args()

    config = load_config(args.config)
    default_destination = Path(config["destination"]).expanduser().resolve()
    db_path = APP_DIR / "omnivault.db"
    conn = connect_db(db_path)

    if args.init:
        print(f"Config:      {args.config}")
        print(f"Destination: {default_destination}")
        print(f"Database:    {db_path}")
        print("Initialized. Review config.json before running --apply.")
        conn.close()
        return

    try:
        _dedup.run_scan(
            config,
            conn,
            db_path,
            apply=args.apply,
            source_filter=args.source,
            use_cache=not args.no_cache,
            app_dir=APP_DIR,
            replace_fn=os.replace,
        )
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        conn.close()


__all__ = [
    "APP_DIR",
    "CATEGORY_BY_EXT",
    "DEFAULT_CONFIG",
    "DEFAULT_CONFIG_DATA",
    "atomic_move",
    "build_destination",
    "category_for",
    "connect_db",
    "drive_profile",
    "is_protected_path",
    "iter_source_files",
    "load_config",
    "main",
    "pick_preferred_drive",
    "process_file",
    "record_event",
    "resolve_source_targets",
    "run_sanity_checks",
    "safe_destination",
    "sha256_file",
]

if __name__ == "__main__":
    main()

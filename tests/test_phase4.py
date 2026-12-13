#!/usr/bin/env python3
"""Phase 4 tests: flock overlap guard, notify-send alerts, fs_watcher, and systemd units."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from omnivault import cli
from omnivault.core.locking import ScanLockError, acquire_scan_lock
from omnivault.ui.notifier import notify_scan_summary, send_notification
from omnivault.watchers.fs_watcher import watch_sources


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


class OmniVaultPhase4Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app_dir = self.root / "app"
        self.src = self.root / "Downloads"
        self.dest = self.root / "DataVault"
        self.db_path = self.app_dir / "omnivault.db"
        self.cfg_path = self.root / "config.json"
        self.src.mkdir(parents=True)
        self.config = {
            "destination": str(self.dest),
            "sources": [
                {
                    "path": str(self.src),
                    "label": "Downloads",
                    "destination": str(self.dest),
                    "quarantine": str(self.app_dir / "quarantine"),
                }
            ],
            "protected_roots": [],
            "protected_names": [".git", "__pycache__"],
            "project_markers": [".git", "pyproject.toml"],
            "ignored_extensions": [".part", ".crdownload", ".tmp"],
            "max_file_age_minutes": 5,
            "preserve_source_subfolders": True,
            "quarantine_duplicates": True,
            "dedup_scope": "storage_aware",
        }
        self.cfg_path.write_text(json.dumps(self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_flock_prevents_overlapping_runs(self) -> None:
        lock_file = self.app_dir / "omnivault.lock"
        with acquire_scan_lock(lock_file, blocking=False):
            with self.assertRaises(ScanLockError):
                with acquire_scan_lock(lock_file, blocking=False):
                    pass

            # CLI `ov scan --apply` must exit cleanly with code 3 when lock is held
            rc, _ = self._run_ov(
                "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply"
            )
            self.assertEqual(rc, 3)

        # Lock released cleanly -> next acquire succeeds
        with acquire_scan_lock(lock_file, blocking=False):
            pass

    def test_notifier_graceful_fallback_and_dispatch(self) -> None:
        # Headless (empty env) degrades gracefully without raising
        self.assertFalse(send_notification("Title", "Body", notify_bin="/usr/bin/notify-send", env={}))
        # Dry-run never alerts
        self.assertFalse(
            notify_scan_summary(
                {"MOVE": 2, "DUPLICATE": 3, "ERROR": 0},
                apply=False,
                notify_bin="/usr/bin/notify-send",
                env={"DISPLAY": ":0"},
            )
        )

        with mock.patch("omnivault.ui.notifier.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess([], 0)
            sent = notify_scan_summary(
                {"MOVE": 1, "DUPLICATE": 2, "ERROR": 0},
                apply=True,
                notify_bin="/usr/bin/notify-send",
                env={"DISPLAY": ":0"},
            )
            self.assertTrue(sent)
            cmd = mock_run.call_args[0][0]
            self.assertIn("--app-name=OmniVault", cmd)
            self.assertIn("2 duplicate(s) quarantined", cmd[-1])

    def test_watcher_debounce_project_guard_and_lock_skip(self) -> None:
        f1 = self.src / "doc.pdf"
        f2 = self.src / "doc_dup.pdf"
        part = self.src / "downloading.part"
        repo_file = self.src / "myproj" / "main.py"
        (self.src / "myproj" / ".git").mkdir(parents=True)
        for p, data in [
            (f1, b"same-pdf"),
            (f2, b"same-pdf"),
            (part, b"partial"),
            (repo_file, b"print('hi')"),
        ]:
            p.write_bytes(data)
            _backdate(p)

        # Held lock skips scan cleanly without crashing
        lock_file = self.app_dir / "omnivault.lock"
        with acquire_scan_lock(lock_file, blocking=False):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s_locked = watch_sources(
                    self.config,
                    self.db_path,
                    apply=True,
                    interval_s=0.01,
                    debounce_s=0.0,
                    backend="poll",
                    notify=False,
                    max_cycles=1,
                    app_dir=self.app_dir,
                )
            self.assertEqual(s_locked["scans"], 0)
            self.assertEqual(s_locked["lock_skips"], 1)

        # Now lock is free -> watcher applies scan, quarantines duplicate, leaves .part and .git untouched
        buf = io.StringIO()
        with (
            mock.patch("omnivault.watchers.fs_watcher.notify_scan_summary", return_value=True) as mock_n,
            contextlib.redirect_stdout(buf),
        ):
            s_ok = watch_sources(
                self.config,
                self.db_path,
                apply=True,
                interval_s=0.01,
                debounce_s=0.0,
                backend="poll",
                notify=True,
                max_cycles=1,
                app_dir=self.app_dir,
            )
        self.assertEqual(s_ok["scans"], 1)
        self.assertEqual(s_ok["notified"], 1)
        mock_n.assert_called_once()
        self.assertTrue(part.exists())
        self.assertTrue(repo_file.exists())
        self.assertEqual(len(list(self.dest.rglob("*.pdf"))), 1)
        self.assertEqual(len(list((self.app_dir / "quarantine").rglob("*.pdf"))), 1)

    def test_systemd_unit_generation_dry_run_and_apply(self) -> None:
        unit_dir = self.root / "systemd_user"
        rc_dry, out_dry = self._run_ov(
            "service", "install",
            "--config", str(self.cfg_path),
            "--db", str(self.db_path),
            "--unit-dir", str(unit_dir),
        )
        self.assertEqual(rc_dry, 0)
        self.assertIn("Dry-run only", out_dry)
        self.assertFalse(unit_dir.exists())

        rc_app, _ = self._run_ov(
            "service", "install",
            "--config", str(self.cfg_path),
            "--db", str(self.db_path),
            "--unit-dir", str(unit_dir),
            "--apply",
        )
        self.assertEqual(rc_app, 0)
        svc = (unit_dir / "omnivault.service").read_text()
        tmr = (unit_dir / "omnivault.timer").read_text()
        self.assertIn("flock -n", svc)
        self.assertIn("scan --config", svc)
        self.assertIn("OnBootSec=5min", tmr)
        self.assertIn("OnUnitActiveSec=12h", tmr)


if __name__ == "__main__":
    unittest.main()


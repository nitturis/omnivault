#!/usr/bin/env python3
"""Phase 6 tests: archive-vs-extracted parity, dpkg/history correlation, RUNBOOK.md, and ov clean."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import tarfile
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from omnivault import cli
from omnivault.core.archive_inspector import audit_archives, read_archive_manifest
from omnivault.core.lifecycle import correlate_dpkg_log, correlate_shell_history, run_cleanup
from omnivault.core.provenance import capture_provenance
from omnivault.core.xattr_manager import read_provenance_xattrs
from omnivault.db.repository import connect_db


def _set_age_days(path: Path, days: float) -> None:
    ts = time.time() - days * 86400
    os.utime(path, (ts, ts))


class OmniVaultPhase6Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = self.root / "Downloads"
        self.dest = self.root / "DataVault"
        self.db_path = self.root / "app" / "omnivault.db"
        self.cfg_path = self.root / "config.json"
        self.src.mkdir(parents=True)
        self.config = {
            "destination": str(self.dest),
            "sources": [
                {
                    "path": str(self.src),
                    "label": "Downloads",
                    "destination": str(self.dest),
                    "quarantine": str(self.root / "app" / "quarantine"),
                }
            ],
            "protected_roots": [],
            "protected_names": [".git", "__pycache__"],
            "project_markers": [".git"],
            "ignored_extensions": [".part", ".tmp"],
            "max_file_age_minutes": 5,
            "preserve_source_subfolders": True,
            "quarantine_duplicates": True,
            "dedup_scope": "storage_aware",
            "installer_ttl_days": 14,
        }
        self.cfg_path.write_text(json.dumps(self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_archive_inspector_classifications_and_provenance_inheritance(self) -> None:
        # 1. exact_match zip + extracted folder
        z_exact = self.src / "toolkit.zip"
        with zipfile.ZipFile(z_exact, "w") as zf:
            zf.writestr("toolkit/readme.txt", "hello toolkit")
            zf.writestr("toolkit/bin/run.sh", "#!/bin/sh\necho ok\n")
        _set_age_days(z_exact, 20)

        # 2. partial_or_modified zip (extracted file edited post-unpack)
        z_mod = self.src / "edited.zip"
        with zipfile.ZipFile(z_mod, "w") as zf:
            zf.writestr("config.ini", "mode=prod\n")
            zf.writestr("extra.txt", "unchanged\n")
        _set_age_days(z_mod, 20)

        # 3. unextracted tar.gz
        t_unext = self.src / "solo.tar.gz"
        raw_tar = io.BytesIO(b"tar-member-data")
        with tarfile.open(t_unext, "w:gz") as tf:
            ti = tarfile.TarInfo("solo/data.txt")
            ti.size = len(raw_tar.getvalue())
            tf.addfile(ti, raw_tar)
        _set_age_days(t_unext, 20)

        # Verify read-only manifest never creates directories
        manifest = read_archive_manifest(z_exact)
        self.assertEqual(len(manifest), 2)
        self.assertFalse((self.src / "toolkit").exists())

        # Scan archives into DataVault first (without extracted dirs yet)
        rc, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc, 0)

        # Attach origin provenance onto toolkit.zip in DB + xattr
        conn = connect_db(self.db_path)
        z_row = conn.execute(
            "SELECT id, current_path FROM files WHERE original_filename='toolkit.zip'"
        ).fetchone()
        capture_provenance(
            conn,
            Path(z_row["current_path"]),
            file_id=int(z_row["id"]),
            origin_url="https://example.org/toolkit.zip",
            tab_title="Toolkit Release",
            write_xattr=True,
        )

        # Create extracted directories in search root (Downloads) + one orphan folder
        extract_root = self.src
        (extract_root / "toolkit" / "bin").mkdir(parents=True)
        (extract_root / "toolkit" / "readme.txt").write_text("hello toolkit")
        (extract_root / "toolkit" / "bin" / "run.sh").write_text("#!/bin/sh\necho ok\n")

        (extract_root / "edited").mkdir()
        (extract_root / "edited" / "config.ini").write_text("mode=EDITED-LOCALLY\n")
        (extract_root / "edited" / "extra.txt").write_text("unchanged\n")

        (extract_root / "orphan_folder").mkdir()
        (extract_root / "orphan_folder" / "notes.txt").write_text("no archive")

        audit = audit_archives(conn, search_dirs=[extract_root], link_provenance=True)
        by_name = {Path(a["archive_path"]).name: a for a in audit["archives"]}
        self.assertEqual(by_name["toolkit.zip"]["classification"], "exact_match")
        self.assertEqual(by_name["toolkit.zip"]["provenance_inherited"], 2)
        self.assertEqual(by_name["edited.zip"]["classification"], "partial_or_modified")
        self.assertEqual(by_name["edited.zip"]["modified_members"], 1)
        self.assertEqual(by_name["solo.tar.gz"]["classification"], "unextracted_archive")
        self.assertTrue(any(o["directory"].endswith("orphan_folder") for o in audit["orphans"]))

        # Verify inherited origin_url persisted to extracted file's xattr + DB
        x_extracted = read_provenance_xattrs(extract_root / "toolkit" / "readme.txt")
        self.assertEqual(x_extracted["origin_url"], "https://example.org/toolkit.zip")
        conn.close()

    def test_lifecycle_dpkg_history_runbook_and_clean_governance(self) -> None:
        # Old installed .deb (30d), young .AppImage (1d), exact_match zip (30d), modified zip (30d)
        deb = self.src / "cooltool_1.4.0_amd64.deb"
        young = self.src / "fresh_editor.AppImage"
        z_exact = self.src / "exact_pack.zip"
        z_mod = self.src / "modified_pack.zip"
        deb.write_bytes(b"deb-package-bytes")
        young.write_bytes(b"appimage-bytes")
        with zipfile.ZipFile(z_exact, "w") as zf:
            zf.writestr("hello.txt", "exact-content")
        with zipfile.ZipFile(z_mod, "w") as zf:
            zf.writestr("cfg.txt", "original-content")

        _set_age_days(deb, 30)
        _set_age_days(young, 1)
        _set_age_days(z_exact, 30)
        _set_age_days(z_mod, 30)

        rc_scan, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc_scan, 0)

        # Extracted folders: exact_pack matches; modified_pack has modified content
        (self.src / "exact_pack").mkdir()
        (self.src / "exact_pack" / "hello.txt").write_text("exact-content")
        (self.src / "modified_pack").mkdir()
        (self.src / "modified_pack" / "cfg.txt").write_text("changed-content")

        dpkg_log = self.root / "dpkg.log"
        dpkg_log.write_text(
            "2026-11-10 09:00:00 install cooltool:amd64 <none> 1.4.0\n"
            "2026-11-10 09:00:02 status installed cooltool:amd64 1.4.0\n"
        )
        bash_hist = self.root / ".bash_history"
        bash_hist.write_text(
            "ls -la\n"
            "sudo dpkg -i ~/Downloads/cooltool_1.4.0_amd64.deb\n"
            "unzip exact_pack.zip -d exact_pack\n"
        )

        self.assertEqual(len(correlate_dpkg_log(deb, dpkg_logs=[dpkg_log])), 1)
        self.assertTrue(any("cooltool_1.4.0_amd64.deb" in h for h in correlate_shell_history(deb, history_paths=[bash_hist])))

        conn = connect_db(self.db_path)
        deb_row = conn.execute(
            "SELECT id, current_path FROM files WHERE original_filename='cooltool_1.4.0_amd64.deb'"
        ).fetchone()
        capture_provenance(
            conn,
            Path(deb_row["current_path"]),
            file_id=int(deb_row["id"]),
            origin_url="https://pkg.example.com/cooltool_1.4.0_amd64.deb",
            tab_title="CoolTool Downloads",
        )

        # Dry-run produces zero moves and zero RUNBOOK.md files
        dry = run_cleanup(
            conn,
            self.config,
            ttl_days=14,
            approve=False,
            search_dirs=[self.src],
            dpkg_logs=[dpkg_log],
            history_paths=[bash_hist],
            app_dir=self.root / "app",
        )
        self.assertFalse(dry["approved"])
        self.assertEqual(dry["counts"]["quarantined_installers"], 1)
        self.assertEqual(dry["counts"]["quarantined_archives"], 1)
        self.assertEqual(dry["counts"]["flagged_review"], 1)
        self.assertEqual(dry["counts"]["skipped_young"], 1)
        self.assertEqual(dry["counts"]["runbooks_written"], 0)
        self.assertTrue(Path(deb_row["current_path"]).exists())

        # Approve executes quarantine + RUNBOOK.md generation, preserving modified_pack.zip and fresh_editor.AppImage
        app = run_cleanup(
            conn,
            self.config,
            ttl_days=14,
            approve=True,
            search_dirs=[self.src],
            dpkg_logs=[dpkg_log],
            history_paths=[bash_hist],
            app_dir=self.root / "app",
        )
        self.assertTrue(app["approved"])
        self.assertEqual(app["counts"]["runbooks_written"], 2)
        self.assertFalse(Path(deb_row["current_path"]).exists())
        self.assertTrue(any((self.root / "app" / "quarantine" / "installers").rglob("cooltool_1.4.0_amd64.deb")))
        self.assertTrue(any((self.root / "app" / "quarantine" / "archives").rglob("exact_pack.zip")))
        self.assertTrue(any(self.dest.rglob("modified_pack.zip")))
        self.assertTrue(any(self.dest.rglob("fresh_editor.AppImage")))

        runbooks = list(self.dest.rglob("*__RUNBOOK.md"))
        self.assertEqual(len(runbooks), 2)
        deb_rb = [r for r in runbooks if "cooltool" in r.name][0].read_text()
        self.assertIn("https://pkg.example.com/cooltool_1.4.0_amd64.deb", deb_rb)
        self.assertIn("install cooltool:amd64", deb_rb)
        self.assertIn("sudo dpkg -i", deb_rb)
        conn.close()

        # Restoring quarantined installer via `ov restore` works cleanly
        rc_rest, _ = self._run_ov("restore", str(deb_row["id"]), "--apply", "--db", str(self.db_path))
        self.assertEqual(rc_rest, 0)
        self.assertTrue(Path(deb_row["current_path"]).exists())


if __name__ == "__main__":
    unittest.main()


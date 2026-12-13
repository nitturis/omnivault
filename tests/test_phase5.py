#!/usr/bin/env python3
"""Phase 5 tests: provenance capture, Linux xattr persistence, Native Messaging, and places.sqlite."""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from omnivault import cli
from omnivault.bridge.install_manifest import install_native_manifests
from omnivault.bridge.native_host import read_native_message, serve_stdio, write_native_message
from omnivault.core.provenance import capture_provenance, query_firefox_places, read_proc_cmdline
from omnivault.core.xattr_manager import read_provenance_xattrs, set_xattr_tag, write_provenance_xattrs
from omnivault.db.repository import connect_db


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


class OmniVaultPhase5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.src = self.root / "Downloads"
        self.dest = self.root / "DataVault"
        self.db_path = self.root / "app" / "omnivault.db"
        self.cfg_path = self.root / "config.json"
        self.src.mkdir(parents=True)
        self.cfg_path.write_text(
            json.dumps(
                {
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
                }
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_xattr_persistence_and_graceful_fallback(self) -> None:
        fp = self.src / "sample.pdf"
        fp.write_bytes(b"sample-bytes")
        res = write_provenance_xattrs(
            fp,
            sha256="abc123",
            origin_url="https://example.org/sample.pdf",
            tab_title="Sample PDF",
        )
        self.assertTrue(res["sha256"])
        self.assertTrue(res["origin_url"])
        tags = read_provenance_xattrs(fp)
        self.assertEqual(tags["sha256"], "abc123")
        self.assertEqual(tags["origin_url"], "https://example.org/sample.pdf")
        self.assertEqual(tags["tab_title"], "Sample PDF")

        with mock.patch("omnivault.core.xattr_manager.os.setxattr", side_effect=OSError(errno.ENOTSUP, "unsupported")):
            self.assertFalse(set_xattr_tag(fp, "origin_url", "https://example.org"))

    def test_native_host_preflight_record_and_scan_xattr_survival(self) -> None:
        dl = self.src / "paper.pdf"
        payload = b"research-paper-content-123"
        dl.write_bytes(payload)
        _backdate(dl)

        # Send ping + record_download through Native Messaging stdio framing
        in_buf = io.BytesIO()
        out_buf = io.BytesIO()
        write_native_message(in_buf, {"action": "ping"})
        write_native_message(
            in_buf,
            {
                "action": "record_download",
                "path": str(dl),
                "url": "https://arxiv.org/pdf/2501.00001.pdf",
                "referrer": "https://arxiv.org/abs/2501.00001",
                "tabTitle": "Attention Study",
                "fileSize": len(payload),
            },
        )
        in_buf.seek(0)
        rc = serve_stdio(self.db_path, stdin=in_buf, stdout=out_buf)
        self.assertEqual(rc, 0)

        out_buf.seek(0)
        ping_reply = read_native_message(out_buf)
        rec_reply = read_native_message(out_buf)
        self.assertTrue(ping_reply["ok"])
        self.assertTrue(rec_reply["ok"])
        self.assertTrue(rec_reply["xattr_written"])
        self.assertEqual(
            read_provenance_xattrs(dl)["origin_url"],
            "https://arxiv.org/pdf/2501.00001.pdf",
        )

        # Organize file via `ov scan --apply` -> provenance & xattrs survive on moved target
        rc_scan, _ = self._run_ov(
            "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply"
        )
        self.assertEqual(rc_scan, 0)
        moved = list(self.dest.rglob("paper.pdf"))
        self.assertEqual(len(moved), 1)
        moved_xattrs = read_provenance_xattrs(moved[0])
        self.assertEqual(moved_xattrs["origin_url"], "https://arxiv.org/pdf/2501.00001.pdf")
        self.assertEqual(moved_xattrs["tab_title"], "Attention Study")
        self.assertTrue(len(moved_xattrs["sha256"]) == 64)

        # Pre-flight check via Native Messaging cancels duplicate by URL+size and filename+size
        pf_in = io.BytesIO()
        pf_out = io.BytesIO()
        write_native_message(
            pf_in,
            {
                "action": "preflight_check",
                "url": "https://arxiv.org/pdf/2501.00001.pdf",
                "filename": "renamed.pdf",
                "fileSize": len(payload),
            },
        )
        write_native_message(
            pf_in,
            {
                "action": "preflight_check",
                "url": "https://mirror.example.net/paper.pdf",
                "filename": "paper.pdf",
                "fileSize": len(payload),
            },
        )
        write_native_message(
            pf_in,
            {
                "action": "preflight_check",
                "url": "https://example.net/new.pdf",
                "filename": "new.pdf",
                "fileSize": 999999,
            },
        )
        pf_in.seek(0)
        serve_stdio(self.db_path, stdin=pf_in, stdout=pf_out)
        pf_out.seek(0)
        r1 = read_native_message(pf_out)
        r2 = read_native_message(pf_out)
        r3 = read_native_message(pf_out)
        self.assertEqual(r1["action"], "cancel")
        self.assertEqual(r1["reason"], "origin_url_and_size")
        self.assertEqual(r2["action"], "cancel")
        self.assertEqual(r2["reason"], "filename_and_size")
        self.assertEqual(r3["action"], "allow")

    def test_firefox_places_fallback_and_proc_cmdline(self) -> None:
        places_db = self.root / "places.sqlite"
        ff_file = self.src / "installer.deb"
        ff_file.write_bytes(b"deb-bytes")

        pconn = sqlite3.connect(places_db)
        pconn.executescript(
            """
            CREATE TABLE moz_places (id INTEGER PRIMARY KEY, url TEXT, title TEXT);
            CREATE TABLE moz_anno_attributes (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE moz_annos (
                id INTEGER PRIMARY KEY, place_id INTEGER, anno_attribute_id INTEGER,
                content TEXT, dateAdded INTEGER
            );
            INSERT INTO moz_places(id, url, title)
              VALUES (1, 'https://releases.example.com/app.deb', 'Download App');
            INSERT INTO moz_anno_attributes(id, name)
              VALUES (1, 'downloads/destinationFileURI');
            INSERT INTO moz_annos(id, place_id, anno_attribute_id, content, dateAdded)
              VALUES (1, 1, 1, ?, 1700000000);
            """
        )
        pconn.execute(
            "UPDATE moz_annos SET content = ? WHERE id = 1",
            (ff_file.resolve().as_uri(),),
        )
        pconn.commit()
        pconn.close()

        hit = query_firefox_places(ff_file, places_paths=[places_db])
        self.assertIsNotNone(hit)
        self.assertEqual(hit["origin_url"], "https://releases.example.com/app.deb")
        self.assertEqual(hit["tab_title"], "Download App")

        conn = connect_db(self.db_path)
        prov = capture_provenance(conn, ff_file, places_paths=[places_db], write_xattr=True)
        conn.close()
        self.assertEqual(prov["origin_url"], "https://releases.example.com/app.deb")
        self.assertEqual(read_provenance_xattrs(ff_file)["origin_url"], "https://releases.example.com/app.deb")
        self.assertIsNotNone(read_proc_cmdline(os.getpid()))

    def test_bridge_manifest_install_and_extension_files(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        mv3 = json.loads((repo_root / "browser_extension" / "manifest.json").read_text())
        self.assertEqual(mv3["manifest_version"], 3)
        self.assertIn("nativeMessaging", mv3["permissions"])
        self.assertIn("downloads", mv3["permissions"])

        launcher = self.root / "app" / "omnivault-native-host"
        targets = {
            "chrome": self.root / "chrome" / "com.omnivault.bridge.json",
            "firefox": self.root / "firefox" / "com.omnivault.bridge.json",
        }
        dry = install_native_manifests(
            db_path=self.db_path, launcher_path=launcher, targets=targets, write_files=False
        )
        self.assertFalse(dry["written"])
        self.assertFalse(launcher.exists())

        app = install_native_manifests(
            db_path=self.db_path, launcher_path=launcher, targets=targets, write_files=True
        )
        self.assertTrue(app["written"])
        self.assertTrue(launcher.exists())
        self.assertTrue(os.access(launcher, os.X_OK))
        chrome_json = json.loads(targets["chrome"].read_text())
        ff_json = json.loads(targets["firefox"].read_text())
        self.assertEqual(chrome_json["path"], str(launcher))
        self.assertIn("allowed_origins", chrome_json)
        self.assertIn("allowed_extensions", ff_json)


if __name__ == "__main__":
    unittest.main()


#!/usr/bin/env python3
"""Phase 2 tests: incremental hash cache, ov CLI subcommands, and restore workflow."""
from __future__ import annotations

import contextlib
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
from omnivault.core import hasher


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


class OmniVaultPhase2Tests(unittest.TestCase):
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
                    "sources": [{"path": str(self.src), "label": "Downloads"}],
                    "protected_roots": [],
                    "protected_names": [".git", "__pycache__"],
                    "project_markers": [".git", "pyproject.toml"],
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

    def test_incremental_hash_cache_skips_rehash_and_invalidates_on_change(self) -> None:
        f1 = self.src / "big_paper.pdf"
        f2 = self.src / "dataset.parquet"
        f1.write_bytes(b"pdf-content-v1")
        f2.write_bytes(b"parquet-content-v1")
        _backdate(f1)
        _backdate(f2)

        rc1, out1 = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc1, 0)
        self.assertIn("hits=0, hashed=2", out1)

        # Second scan on unchanged files must not invoke sha256_file at all
        with mock.patch.object(hasher, "sha256_file", side_effect=AssertionError("should use cache")):
            rc2, out2 = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc2, 0)
        self.assertIn("hits=2, hashed=0", out2)

        # Modify f1 -> invalidates f1 only, f2 remains cached
        f1.write_bytes(b"pdf-content-v2-modified")
        _backdate(f1, 1800)
        rc3, out3 = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc3, 0)
        self.assertIn("hits=1, hashed=1", out3)

        # --no-cache forces rehashing both
        rc4, out4 = self._run_ov(
            "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--no-cache"
        )
        self.assertEqual(rc4, 0)
        self.assertIn("hits=0, hashed=2", out4)

    def test_ov_find_status_duplicates_report_and_restore(self) -> None:
        doc = self.src / "research_paper.pdf"
        dup = self.src / "research_paper_copy.pdf"
        ds = self.src / "metrics.parquet"
        doc.write_bytes(b"same-paper-bytes")
        dup.write_bytes(b"same-paper-bytes")
        ds.write_bytes(b"metrics-bytes")
        _backdate(doc)
        _backdate(dup)
        _backdate(ds)

        with mock.patch("omnivault.config.APP_DIR", self.root / "app"):
            rc, _ = self._run_ov(
                "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply"
            )
        self.assertEqual(rc, 0)

        # ov scan --vault hits cache for moved active files
        with mock.patch.object(hasher, "sha256_file", side_effect=AssertionError("vault should hit cache")):
            rc_v, out_v = self._run_ov(
                "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--vault"
            )
        self.assertEqual(rc_v, 0)
        self.assertIn("checked=2, cache_hits=2, hashed=0", out_v)

        # ov find by query, category, ext, hash prefix
        rc_f1, out_f1 = self._run_ov("find", "research_paper", "--db", str(self.db_path))
        self.assertEqual(rc_f1, 0)
        self.assertIn("Matches shown: 1", out_f1)

        rc_f2, out_f2 = self._run_ov("find", "--category", "Datasets", "--ext", "parquet", "--db", str(self.db_path))
        self.assertEqual(rc_f2, 0)
        self.assertIn("metrics.parquet", out_f2)

        digest_prefix = hasher.sha256_file(list(self.dest.rglob("*.pdf"))[0])[:10]
        rc_f3, out_f3 = self._run_ov("find", "--hash", digest_prefix, "--db", str(self.db_path))
        self.assertEqual(rc_f3, 0)
        self.assertIn("Matches shown: 1", out_f3)

        # ov status & ov report --storage
        rc_st, out_st = self._run_ov("status", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc_st, 0)
        self.assertIn("active", out_st)
        self.assertIn("duplicate_quarantined", out_st)

        rc_rp, out_rp = self._run_ov(
            "report", "--storage", "--config", str(self.cfg_path), "--db", str(self.db_path)
        )
        self.assertEqual(rc_rp, 0)
        self.assertIn("Active Storage by Category:", out_rp)

        # ov duplicates
        rc_dups, out_dups = self._run_ov("duplicates", "--status", "quarantined", "--db", str(self.db_path))
        self.assertEqual(rc_dups, 0)
        self.assertIn("Duplicate Records (quarantined): 1", out_dups)

        # ov restore dry-run then apply
        conn = sqlite3.connect(self.db_path)
        q_id, orig_path, q_path = conn.execute(
            "SELECT id, original_path, current_path FROM files WHERE status='duplicate_quarantined'"
        ).fetchone()
        conn.close()

        rc_rd, out_rd = self._run_ov("restore", str(q_id), "--db", str(self.db_path))
        self.assertEqual(rc_rd, 0)
        self.assertIn("RESTORE", out_rd)
        self.assertTrue(Path(q_path).exists())
        self.assertFalse(Path(orig_path).exists())

        rc_ra, out_ra = self._run_ov("restore", str(q_id), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc_ra, 0)
        self.assertIn("RESTORED", out_ra)
        self.assertFalse(Path(q_path).exists())
        self.assertTrue(Path(orig_path).exists())

        conn = sqlite3.connect(self.db_path)
        status_after = conn.execute("SELECT status FROM files WHERE id=?", (q_id,)).fetchone()[0]
        restored_ev = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='restored'").fetchone()[0]
        conn.close()
        self.assertEqual(status_after, "active")
        self.assertEqual(restored_ev, 1)


if __name__ == "__main__":
    unittest.main()


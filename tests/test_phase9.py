#!/usr/bin/env python3
"""Phase 9 tests: db backup/rebuild from DataVault+xattr, interrupted copy recovery, drive scoring, benchmarks."""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from omnivault import cli
from omnivault.config import pick_preferred_drive, rank_destinations
from omnivault.core.recovery import recover_interrupted_copies
from omnivault.core.xattr_manager import read_provenance_xattrs, write_provenance_xattrs
from omnivault.db.repository import connect_db


class OmniVaultPhase9Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.dest = self.root / "DataVault"
        self.quarantine = self.root / "app" / "quarantine"
        self.downloads = self.root / "Downloads"
        self.db_path = self.root / "app" / "omnivault.db"
        self.cfg_path = self.root / "config.json"

        self.downloads.mkdir(parents=True)
        self.dest.mkdir(parents=True)
        self.quarantine.mkdir(parents=True)

        self.config = {
            "destination": str(self.dest),
            "sources": [
                {
                    "path": str(self.downloads),
                    "label": "Downloads",
                    "destination": str(self.dest),
                    "quarantine": str(self.quarantine),
                }
            ],
            "protected_roots": [],
            "protected_names": [".git", "__pycache__"],
            "project_markers": [".git"],
            "ignored_extensions": [".part", ".tmp"],
            "max_file_age_minutes": 0,
            "preserve_source_subfolders": True,
            "quarantine_duplicates": True,
            "dedup_scope": "storage_aware",
            "storage_min_free_pct": 10.0,
            "storage_min_free_gib": 1.0,
        }
        self.cfg_path.write_text(json.dumps(self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def test_db_backup_creates_integrity_checked_copy(self) -> None:
        f1 = self.downloads / "report.txt"
        f1.write_text("quarterly revenue notes")

        rc, _ = self._run_ov(
            "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply"
        )
        self.assertEqual(rc, 0)

        backup_file = self.root / "backups" / "manual_backup.db"
        rc_b, out_b = self._run_ov(
            "db", "backup", "--config", str(self.cfg_path), "--db", str(self.db_path), "--out", str(backup_file)
        )
        self.assertEqual(rc_b, 0)
        self.assertIn("SQLite Backup:", out_b)
        self.assertIn("integrity=ok", out_b)
        self.assertTrue(backup_file.exists())

        bconn = sqlite3.connect(backup_file)
        try:
            self.assertEqual(bconn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            cnt = bconn.execute("SELECT COUNT(*) FROM files WHERE status='active'").fetchone()[0]
            self.assertEqual(cnt, 1)
        finally:
            bconn.close()

    def test_db_rebuild_restores_index_and_xattr_provenance_after_deletion(self) -> None:
        f1 = self.downloads / "paper.pdf"
        f1.write_bytes(b"%PDF-1.4\nunique phase9 paper content\n")
        dup = self.downloads / "paper_copy.pdf"
        dup.write_bytes(b"%PDF-1.4\nunique phase9 paper content\n")

        rc, _ = self._run_ov(
            "scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply"
        )
        self.assertEqual(rc, 0)

        conn = connect_db(self.db_path)
        try:
            active_row = conn.execute(
                "SELECT id, sha256, current_path, category, source_label FROM files WHERE status='active'"
            ).fetchone()
            q_row = conn.execute(
                "SELECT id, current_path, status FROM files WHERE status='duplicate_quarantined'"
            ).fetchone()
        finally:
            conn.close()

        self.assertIsNotNone(active_row)
        self.assertIsNotNone(q_row)
        active_path = Path(active_row["current_path"])

        rc_p, _ = self._run_ov(
            "provenance",
            "--config",
            str(self.cfg_path),
            "--db",
            str(self.db_path),
            str(active_path),
            "--url",
            "https://arxiv.org/pdf/2501.00001.pdf",
            "--referrer",
            "https://arxiv.org/abs/2501.00001",
            "--title",
            "Phase 9 Paper",
        )
        self.assertEqual(rc_p, 0)

        # Ensure xattrs exist or skip cleanly on filesystems without user.* xattr support.
        xattrs_before = read_provenance_xattrs(active_path)
        if not xattrs_before.get("sha256"):
            ok = write_provenance_xattrs(
                active_path,
                sha256=active_row["sha256"],
                origin_url="https://arxiv.org/pdf/2501.00001.pdf",
                referrer="https://arxiv.org/abs/2501.00001",
                tab_title="Phase 9 Paper",
            )
            if not ok:
                self.skipTest("Filesystem does not support user.* xattrs")

        # Delete the entire SQLite database (and WAL/SHM sidecars if any).
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            p.unlink(missing_ok=True)
        self.assertFalse(self.db_path.exists())

        # Dry-run must not recreate the DB.
        rc_dry, out_dry = self._run_ov(
            "db", "rebuild", "--config", str(self.cfg_path), "--db", str(self.db_path), "--dry-run"
        )
        self.assertEqual(rc_dry, 0)
        self.assertIn("DB Rebuild (DRY-RUN):", out_dry)
        self.assertFalse(self.db_path.exists())

        # Real rebuild with --verify-hashes reconstructs active, quarantined, FTS, provenance, and xattrs.
        rc_reb, out_reb = self._run_ov(
            "db", "rebuild", "--config", str(self.cfg_path), "--db", str(self.db_path), "--verify-hashes"
        )
        self.assertEqual(rc_reb, 0)
        self.assertIn("DB Rebuild (REBUILT):", out_reb)
        self.assertTrue(self.db_path.exists())

        conn2 = connect_db(self.db_path)
        try:
            rebuilt_active = conn2.execute(
                "SELECT id, sha256, current_path, category, source_label FROM files WHERE status='active'"
            ).fetchone()
            rebuilt_q = conn2.execute(
                "SELECT status, current_path FROM files WHERE current_path=?",
                (q_row["current_path"],),
            ).fetchone()
            prov = conn2.execute(
                "SELECT origin_url, referrer, tab_title FROM file_provenance WHERE file_id=?",
                (rebuilt_active["id"],),
            ).fetchone()
            hc = conn2.execute(
                "SELECT sha256 FROM hash_cache WHERE path=?",
                (str(active_path),),
            ).fetchone()
        finally:
            conn2.close()

        self.assertIsNotNone(rebuilt_active)
        self.assertEqual(rebuilt_active["sha256"], active_row["sha256"])
        self.assertEqual(rebuilt_active["current_path"], str(active_path))
        self.assertEqual(rebuilt_active["category"], active_row["category"])
        self.assertEqual(rebuilt_active["source_label"], "Downloads")
        self.assertIsNotNone(rebuilt_q)
        self.assertEqual(rebuilt_q["status"], "duplicate_quarantined")
        self.assertIsNotNone(prov)
        self.assertEqual(prov["origin_url"], "https://arxiv.org/pdf/2501.00001.pdf")
        self.assertEqual(prov["tab_title"], "Phase 9 Paper")
        self.assertIsNotNone(hc)
        self.assertEqual(hc["sha256"], active_row["sha256"])

        rc_f, out_f = self._run_ov(
            "find", "--config", str(self.cfg_path), "--db", str(self.db_path), "paper"
        )
        self.assertEqual(rc_f, 0)
        self.assertIn(active_path.name, out_f)

        xattrs_after = read_provenance_xattrs(active_path)
        self.assertEqual(xattrs_after.get("sha256"), active_row["sha256"])
        self.assertEqual(xattrs_after.get("origin_url"), "https://arxiv.org/pdf/2501.00001.pdf")
        self.assertEqual(xattrs_after.get("file_id"), str(rebuilt_active["id"]))

    def test_db_recover_dry_run_and_apply_clean_part_files(self) -> None:
        stale = self.dest / "03_Resources" / "Documents" / "2026" / "Downloads" / "broken.pdf.omnivault-part"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"partial-payload-123")

        rc_dry, out_dry = self._run_ov(
            "db", "recover", "--config", str(self.cfg_path), "--dir", str(self.dest)
        )
        self.assertEqual(rc_dry, 0)
        self.assertIn("WOULD_REMOVE_PART", out_dry)
        self.assertTrue(stale.exists())

        res_apply = recover_interrupted_copies([self.dest], apply=True)
        self.assertEqual(res_apply["found"], 1)
        self.assertEqual(res_apply["removed"], 1)
        self.assertEqual(res_apply["reclaimed_bytes"], len(b"partial-payload-123"))
        self.assertFalse(stale.exists())

    def test_storage_aware_drive_scoring_respects_headroom_and_overrides(self) -> None:
        nvme_path = self.root / "nvme_vault"
        sata_path = self.root / "sata_vault"
        sd_path = self.root / "sd_vault"
        for p in (nvme_path, sata_path, sd_path):
            p.mkdir(parents=True, exist_ok=True)

        fake_profiles = {
            str(nvme_path.resolve()): {
                "device": "nvme0n1",
                "media": "nvme",
                "tier": 4,
                "free_bytes": int(4 * 1024**3),
                "used_bytes": int(96 * 1024**3),
                "total_bytes": int(100 * 1024**3),
                "free_pct": 4.0,  # Below default 10% threshold!
            },
            str(sata_path.resolve()): {
                "device": "sda",
                "media": "ssd",
                "tier": 3,
                "free_bytes": int(150 * 1024**3),
                "used_bytes": int(150 * 1024**3),
                "total_bytes": int(300 * 1024**3),
                "free_pct": 50.0,
            },
            str(sd_path.resolve()): {
                "device": "mmcblk0",
                "media": "mmc/sd",
                "tier": 1,
                "free_bytes": int(200 * 1024**3),
                "used_bytes": int(50 * 1024**3),
                "total_bytes": int(250 * 1024**3),
                "free_pct": 80.0,
            },
        }

        def fake_profile(path: Path) -> dict:
            return dict(fake_profiles[str(path.resolve())])

        cfg = dict(self.config)
        cfg["storage_min_free_pct"] = 10.0
        cfg["storage_min_free_gib"] = 5.0

        with mock.patch("omnivault.config.drive_profile", side_effect=fake_profile):
            ranked = rank_destinations([nvme_path, sata_path, sd_path], cfg)
            # Healthy SSD beats nearly-full NVMe (below 10% headroom threshold).
            self.assertEqual(Path(ranked[0]["destination"]), sata_path.resolve())
            self.assertTrue(ranked[0]["healthy"])
            nvme_entry = next(r for r in ranked if Path(r["destination"]) == nvme_path.resolve())
            self.assertFalse(nvme_entry["healthy"])

            winner, reason = pick_preferred_drive(nvme_path, sata_path, cfg)
            self.assertEqual(winner, sata_path)
            self.assertIn("ssd:sda", reason)

            # With drive_tier_overrides promoting mmc/sd to tier 5, sd_vault outranks sata_vault.
            cfg_override = dict(cfg)
            cfg_override["drive_tier_overrides"] = {"mmc/sd": 5}
            winner2, _ = pick_preferred_drive(sata_path, sd_path, cfg_override)
            self.assertEqual(winner2, sd_path)

        rc_dr, out_dr = self._run_ov(
            "db", "drives", "--config", str(self.cfg_path), "--db", str(self.db_path)
        )
        self.assertEqual(rc_dr, 0)
        self.assertIn("Destination Drive Placement Ranking:", out_dr)

    def test_db_benchmark_outputs_throughput_and_cleans_up(self) -> None:
        rc, out = self._run_ov(
            "db",
            "benchmark",
            "--config",
            str(self.cfg_path),
            "--db",
            str(self.db_path),
            "--size-mb",
            "4",
            "--dir",
            str(self.root),
        )
        self.assertEqual(rc, 0)
        self.assertIn("Benchmark (4 MiB", out)
        self.assertIn("MiB/s", out)
        leftovers = list(self.root.glob("ov_bench_*.bin"))
        self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()

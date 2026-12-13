#!/usr/bin/env python3
"""Phase 1 unit and integration tests for OmniVault."""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import omnivault_starter_script as ov  # noqa: E402


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


class OmniVaultPhase1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app_dir = self.root / "app"
        self.src = self.root / "Downloads"
        self.dest = self.root / "DataVault"
        self.src.mkdir(parents=True)
        self.cfg_path = self.root / "config.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_config(self, overrides: dict | None = None) -> Path:
        data = {
            "destination": str(self.dest),
            "sources": [{"path": str(self.src), "label": "Downloads"}],
            "protected_roots": [],
            "protected_names": [".git", "venv", "node_modules", "__pycache__"],
            "project_markers": [".git", "pyproject.toml", "package.json", "Makefile"],
            "ignored_extensions": [".part", ".crdownload", ".tmp", ".desktop"],
            "max_file_age_minutes": 5,
            "preserve_source_subfolders": True,
            "quarantine_duplicates": True,
            "dedup_scope": "storage_aware",
        }
        if overrides:
            data.update(overrides)
        self.cfg_path.write_text(json.dumps(data, indent=2))
        return self.cfg_path

    def _run_cli(self, *args: str) -> str:
        buf = io.StringIO()
        with (
            mock.patch.object(ov, "APP_DIR", self.app_dir),
            mock.patch.object(sys, "argv", ["omnivault", "--config", str(self.cfg_path), *args]),
            contextlib.redirect_stdout(buf),
        ):
            ov.main()
        return buf.getvalue()

    def test_dry_run_produces_zero_mutations(self) -> None:
        f1 = self.src / "report.pdf"
        f2 = self.src / "report_copy.pdf"
        f1.write_bytes(b"identical-pdf-bytes")
        f2.write_bytes(b"identical-pdf-bytes")
        _backdate(f1)
        _backdate(f2)
        self._write_config()

        out = self._run_cli()
        self.assertIn("DRY-RUN", out)
        self.assertIn("MOVE=1, DUPLICATE=1", out)
        self.assertTrue(f1.exists())
        self.assertTrue(f2.exists())
        self.assertFalse(self.dest.exists())

        conn = sqlite3.connect(self.app_dir / "omnivault.db")
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0], 0)
        conn.close()

    def test_apply_intra_and_cross_run_deduplication_and_categories(self) -> None:
        a = self.src / "a.pdf"
        a_dup = self.src / "a_renamed.pdf"
        pq = self.src / "data.parquet"
        dr = self.src / "arch.drawio"
        md = self.src / "weights.safetensors"
        part = self.src / "partial.part"
        desk = self.src / "App.desktop"
        for p, content in [
            (a, b"same-content"),
            (a_dup, b"same-content"),
            (pq, b"parquet-bytes"),
            (dr, b"drawio-bytes"),
            (md, b"model-bytes"),
            (part, b"part-bytes"),
            (desk, b"[Desktop Entry]"),
        ]:
            p.write_bytes(content)
            _backdate(p)
        self._write_config()

        out1 = self._run_cli("--apply")
        self.assertIn("MOVE=4, DUPLICATE=1, CROSS-DUP=0, ERROR=0", out1)
        self.assertTrue(part.exists())
        self.assertTrue(desk.exists())
        self.assertFalse(a.exists())
        self.assertFalse(a_dup.exists())
        pdfs = list(self.dest.rglob("*.pdf"))
        self.assertEqual(len(pdfs), 1)
        self.assertIn(pdfs[0].name, {"a.pdf", "a_renamed.pdf"})
        self.assertTrue(any(self.dest.rglob("Datasets/*/Downloads/data.parquet")))
        self.assertTrue(any(self.dest.rglob("Diagrams/*/Downloads/arch.drawio")))
        self.assertTrue(any(self.dest.rglob("Models/*/Downloads/weights.safetensors")))

        # Second run catches cross-run duplicate against SQLite
        later = self.src / "a_second_run.pdf"
        later.write_bytes(b"same-content")
        _backdate(later)
        out2 = self._run_cli("--apply")
        self.assertIn("MOVE=0, DUPLICATE=1", out2)
        self.assertFalse(later.exists())

        conn = sqlite3.connect(self.app_dir / "omnivault.db")
        active_n = conn.execute("SELECT COUNT(*) FROM files WHERE status='active'").fetchone()[0]
        q_rows = conn.execute(
            "SELECT duplicate_of FROM files WHERE status='duplicate_quarantined'"
        ).fetchall()
        self.assertEqual(active_n, 4)
        self.assertEqual(len(q_rows), 2)
        self.assertTrue(all(r[0] is not None for r in q_rows))
        conn.close()

    def test_project_markers_protected_but_root_marker_does_not_skip_source(self) -> None:
        # Stray marker in source root must not skip Downloads itself
        stray_pkg = self.src / "package.json"
        stray_pkg.write_text("{}")
        _backdate(stray_pkg)

        # Subtree with .git must be untouched
        repo = self.src / "my_repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        note = repo / "notes.md"
        note.write_text("# Keep intact")
        _backdate(note)

        loose = self.src / "loose.pdf"
        loose.write_bytes(b"pdf-data")
        _backdate(loose)
        self._write_config()

        out = self._run_cli("--apply")
        self.assertIn("SANITY WARN  project marker(s) ['package.json'] found directly in source root", out)
        self.assertTrue(note.exists())
        self.assertFalse(loose.exists())
        self.assertTrue(any(self.dest.rglob("loose.pdf")))

    def test_organised_folder_normalization_and_nested_delegation(self) -> None:
        ext_root = self.root / "ext"
        org_root = ext_root / "organised_folder"
        sys_dir = org_root / "systemFiles"
        (org_root / "imageFiles" / "Wall").mkdir(parents=True)
        (org_root / "textFiles").mkdir(parents=True)
        (org_root / "archiveFiles").mkdir(parents=True)
        sys_dir.mkdir(parents=True)

        img = org_root / "imageFiles" / "Wall" / "w.png"
        t1 = org_root / "textFiles" / "dup_name.txt"
        t2 = org_root / "archiveFiles" / "dup_name.txt"
        sys_f = sys_dir / "libfoo.so"
        ext_f = ext_root / "top.csv"

        img.write_bytes(b"png")
        t1.write_bytes(b"text-v1")
        t2.write_bytes(b"text-v2")
        sys_f.write_bytes(b"so")
        ext_f.write_bytes(b"csv")
        for p in (img, t1, t2, sys_f, ext_f):
            _backdate(p)

        ext_dest = self.root / "ExtVault"
        self._write_config({
            "destination": str(ext_dest),
            "sources": [
                {"path": str(ext_root), "label": "ExternalData", "destination": str(ext_dest)},
                {
                    "path": str(org_root),
                    "label": "OrganisedLegacy",
                    "destination": str(ext_dest),
                    "include_label_in_path": False,
                    "strip_leading_dirs": 1,
                },
            ],
            "protected_roots": [str(sys_dir)],
        })

        # Dry-run predicts collision-safe __1 suffix accurately
        dry = self._run_cli()
        self.assertIn("dup_name__1.txt", dry)
        self.assertIn("MOVE=4", dry)

        # Apply moves and normalizes without ExternalData double-walking organised_folder
        res = self._run_cli("--apply")
        self.assertIn("MOVE=4, DUPLICATE=0, CROSS-DUP=0, ERROR=0", res)
        self.assertTrue(sys_f.exists())
        self.assertTrue(any(ext_dest.rglob("Images/*/Wall/w.png")))
        self.assertFalse(any(ext_dest.rglob("*OrganisedLegacy*")))
        self.assertTrue(any(ext_dest.rglob("Documents/*/dup_name.txt")))
        self.assertTrue(any(ext_dest.rglob("Documents/*/dup_name__1.txt")))
        self.assertTrue(any(ext_dest.rglob("Spreadsheets/*/ExternalData/top.csv")))

    def test_atomic_move_cross_device_and_hash_mismatch(self) -> None:
        src_file = self.src / "payload.bin"
        src_file.write_bytes(b"hello-world")
        dst_file = self.dest / "payload.bin"
        digest = ov.sha256_file(src_file)

        real_replace = os.replace
        calls = {"n": 0}

        def fake_replace(a, b):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return real_replace(a, b)

        with mock.patch("omnivault_starter_script.os.replace", side_effect=fake_replace):
            ov.atomic_move(src_file, dst_file, digest)
        self.assertFalse(src_file.exists())
        self.assertEqual(dst_file.read_bytes(), b"hello-world")

        # Hash mismatch retains original source and deletes .omnivault-part
        src_bad = self.src / "bad.bin"
        src_bad.write_bytes(b"original-bytes")
        dst_bad = self.dest / "bad.bin"
        with mock.patch(
            "omnivault_starter_script.os.replace",
            side_effect=OSError(errno.EXDEV, "Invalid cross-device link"),
        ):
            with self.assertRaises(RuntimeError):
                ov.atomic_move(src_bad, dst_bad, "0" * 64)
        self.assertTrue(src_bad.exists())
        self.assertFalse(dst_bad.exists())
        self.assertFalse(dst_bad.with_name("bad.bin.omnivault-part").exists())

    def test_storage_aware_cross_drive_counter_in_apply(self) -> None:
        src_a = self.root / "src_a"
        src_b = self.root / "src_b"
        vault_a = self.root / "vault_a"
        vault_b = self.root / "vault_b"
        src_a.mkdir()
        src_b.mkdir()
        fa = src_a / "shared.pdf"
        fb = src_b / "shared.pdf"
        fa.write_bytes(b"cross-drive-identical")
        fb.write_bytes(b"cross-drive-identical")
        _backdate(fa)
        _backdate(fb)

        self._write_config({
            "sources": [
                {"path": str(src_a), "label": "A", "destination": str(vault_a)},
                {"path": str(src_b), "label": "B", "destination": str(vault_b)},
            ],
            "dedup_scope": "storage_aware",
        })

        out = self._run_cli("--apply")
        self.assertIn("MOVE=1, DUPLICATE=0, CROSS-DUP=1, ERROR=0", out)
        self.assertTrue(any(vault_a.rglob("shared.pdf")))
        self.assertTrue(any(vault_b.rglob("shared.pdf")))

    def test_sanity_checks_and_category_override(self) -> None:
        cfg = {
            "destination": str(self.dest),
            "sources": [{"path": str(self.src), "label": "Downloads"}],
            "protected_roots": [str(self.root / "nonexistent_dir")],
            "project_markers": [".git"],
            "category_extensions": {"Images": [".jp2"]},
        }
        warns = ov.run_sanity_checks(cfg, cfg["sources"], apply=False)
        self.assertTrue(any("protected_roots path missing" in w for w in warns))
        self.assertEqual(ov.category_for(Path("page.jp2"), cfg), "Images")

    def test_prune_empty_dirs_after_move_and_respects_protections(self) -> None:
        from omnivault import cli
        import contextlib, io

        # Nested empty folder after move, plus pre-existing empty folder
        moved_file = self.src / "trip" / "2024" / "ticket.pdf"
        moved_file.parent.mkdir(parents=True)
        moved_file.write_bytes(b"pdf-payload")
        _backdate(moved_file)
        orphan_empty = self.src / "stale" / "sub"
        orphan_empty.mkdir(parents=True)

        # Protected empty dirs MUST NOT be removed:
        proj_empty = self.src / "myrepo" / "empty_pkg"
        (self.src / "myrepo" / ".git").mkdir(parents=True)
        proj_empty.mkdir(parents=True)
        explicit_prot = self.src / "keep_empty"
        explicit_prot.mkdir(parents=True)
        hidden_dir = self.src / ".hidden_state"
        hidden_dir.mkdir(parents=True)
        part_holder = self.src / "partial_dl"
        part_holder.mkdir(parents=True)
        (part_holder / "file.part").write_bytes(b"123")

        self._write_config({"protected_roots": [str(explicit_prot)]})

        # ov prune dry-run previews without deleting anything
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["prune", "--config", str(self.cfg_path)])
        self.assertEqual(rc, 0)
        self.assertIn("WOULD_PRUNE", buf.getvalue())
        self.assertTrue(orphan_empty.exists())

        # scan --apply moves ticket.pdf AND prunes newly emptied subdirs + orphan_empty,
        # while keeping source root, protected_roots, .git projects, hidden dirs, and .part dirs.
        out = self._run_cli("--apply")
        self.assertIn("MOVE=1", out)
        self.assertIn("Pruned empty dirs:", out)
        self.assertTrue(self.src.exists())
        self.assertFalse((self.src / "trip").exists())
        self.assertFalse((self.src / "stale").exists())
        self.assertTrue(proj_empty.exists())
        self.assertTrue(explicit_prot.exists())
        self.assertTrue(hidden_dir.exists())
        self.assertTrue(part_holder.exists())


if __name__ == "__main__":
    unittest.main()

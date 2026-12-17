#!/usr/bin/env python3
"""Phase 3 tests: full-text extraction, FTS5 indexing, tagging, and localhost web UI."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from omnivault import cli
from omnivault.ui.web import create_server


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


def _write_minimal_docx(path: Path, text: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _write_sample_pdf(path: Path, text: str) -> None:
    import fitz  # type: ignore

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


class OmniVaultPhase3Tests(unittest.TestCase):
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
        }
        self.cfg_path.write_text(json.dumps(self.config))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_ov(self, *args: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(list(args))
        return rc, buf.getvalue()

    def _seed_vault(self) -> None:
        pdf_p = self.src / "memory_paper.pdf"
        docx_p = self.src / "design_spec.docx"
        md_p = self.src / "notes.md"
        nb_p = self.src / "analysis.ipynb"
        img_p = self.src / "photo.png"

        _write_sample_pdf(pdf_p, "A deep dive into distributed memory tuning for GPU clusters.")
        _write_minimal_docx(docx_p, "Architecture runbook covering c++: error-503 recovery.")
        md_p.write_text("# OmniVault Notes\nFTS5 full-text search validation.\n")
        nb_p.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["print('notebook_token_42')"]}]}))
        img_p.write_bytes(b"\x89PNG\r\n\x1a\n")
        for p in (pdf_p, docx_p, md_p, nb_p, img_p):
            _backdate(p)

        rc, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc, 0)

    def test_fts_indexing_incremental_caching_and_search(self) -> None:
        self._seed_vault()

        # First index run extracts PDF, DOCX, MD, IPYNB and skips PNG
        rc1, out1 = self._run_ov("index", "--db", str(self.db_path))
        self.assertEqual(rc1, 0)
        self.assertIn("scanned=5, indexed=4, skipped_cached=0, skipped_unsupported=1", out1)

        # Second index run skips all 4 unchanged files via (size_bytes, mtime)
        rc2, out2 = self._run_ov("index", "--db", str(self.db_path))
        self.assertEqual(rc2, 0)
        self.assertIn("indexed=0, skipped_cached=4", out2)

        # Phrase search inside indexed PDF
        rc_q1, out_q1 = self._run_ov(
            "find", "--text", "distributed memory tuning", "--phrase", "--db", str(self.db_path)
        )
        self.assertEqual(rc_q1, 0)
        self.assertIn("memory_paper.pdf", out_q1)
        self.assertIn("snippet:", out_q1)

        # Punctuation/hyphenated FTS query safety (must not raise FTS syntax error)
        rc_q2, out_q2 = self._run_ov("find", "--text", "c++: error-503", "--db", str(self.db_path))
        self.assertEqual(rc_q2, 0)
        self.assertIn("design_spec.docx", out_q2)

        # Notebook cell indexing
        rc_q3, out_q3 = self._run_ov("find", "--text", "notebook_token_42", "--db", str(self.db_path))
        self.assertEqual(rc_q3, 0)
        self.assertIn("analysis.ipynb", out_q3)

        # Tagging via CLI and filtering
        conn = sqlite3.connect(self.db_path)
        pdf_id = conn.execute(
            "SELECT id FROM files WHERE original_filename='memory_paper.pdf'"
        ).fetchone()[0]
        conn.close()

        rc_t1, _ = self._run_ov("tag", str(pdf_id), "ml-paper", "--db", str(self.db_path))
        self.assertEqual(rc_t1, 0)
        rc_t2, out_t2 = self._run_ov("find", "--tag", "ml-paper", "--db", str(self.db_path))
        self.assertEqual(rc_t2, 0)
        self.assertIn("memory_paper.pdf", out_t2)

    def test_localhost_web_ui_search_tag_open_and_quarantine(self) -> None:
        self._seed_vault()
        self._run_ov("index", "--db", str(self.db_path))

        with self.assertRaises(ValueError):
            create_server(self.db_path, self.config, host="0.0.0.0", port=0)

        launched: list[Path] = []
        server = create_server(
            self.db_path,
            self.config,
            host="127.0.0.1",
            port=0,
            launcher=launched.append,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            self.assertIn("OmniVault Local Explorer", html)

            stats = json.loads(urllib.request.urlopen(f"{base}/api/stats").read())
            self.assertEqual(stats["active_count"], 5)
            self.assertEqual(stats["fts_indexed"], 4)

            res = json.loads(
                urllib.request.urlopen(f"{base}/api/search?q=distributed+memory+tuning&mode=fts").read()
            )
            self.assertEqual(res["mode_used"], "fts5")
            self.assertEqual(len(res["items"]), 1)
            pdf_item = res["items"][0]
            self.assertEqual(pdf_item["filename"], "memory_paper.pdf")
            file_id = pdf_item["id"]

            def _post(path: str, payload: dict) -> dict:
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return json.loads(urllib.request.urlopen(req).read())

            # Tagging via API
            tag_res = _post("/api/tag", {"file_id": file_id, "tag": "important", "action": "add"})
            self.assertEqual(tag_res["tags"], ["important"])

            # Open & Reveal actions
            open_res = _post("/api/open", {"file_id": file_id})
            rev_res = _post("/api/reveal", {"file_id": file_id})
            self.assertTrue(open_res["ok"])
            self.assertTrue(rev_res["ok"])
            self.assertEqual(launched[0], Path(pdf_item["current_path"]))
            self.assertEqual(launched[1], Path(pdf_item["current_path"]).parent)

            # Quarantine preview (confirm=false) does not move file
            q_prev = _post("/api/quarantine", {"file_id": file_id, "confirm": False})
            self.assertFalse(q_prev["applied"])
            self.assertTrue(Path(pdf_item["current_path"]).exists())

            # Quarantine confirm=true moves file safely and updates DB
            q_app = _post("/api/quarantine", {"file_id": file_id, "confirm": True})
            self.assertTrue(q_app["applied"])
            self.assertFalse(Path(pdf_item["current_path"]).exists())
            self.assertTrue(Path(q_app["destination_path"]).exists())

            # And ov restore brings it back cleanly
            rc_rest, _ = self._run_ov("restore", str(file_id), "--apply", "--db", str(self.db_path))
            self.assertEqual(rc_rest, 0)
            self.assertTrue(Path(pdf_item["current_path"]).exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_lan_mode_read_only_token_view_and_responsive_frontend(self) -> None:
        self._seed_vault()
        self._run_ov("index", "--db", str(self.db_path))

        server = create_server(
            self.db_path,
            self.config,
            host="0.0.0.0",
            port=0,
            allow_lan=True,
            read_only=True,
            auth_token="lan-secret-123",
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            # Responsive breakpoints, recognizable font stacks, theme & text scale controls
            self.assertIn("@media (min-width: 2100px)", html)
            self.assertIn("@media (max-width: 640px)", html)
            self.assertIn("Atkinson Hyperlegible", html)
            self.assertIn("JetBrains Mono", html)
            self.assertIn("scaleBtn", html)
            self.assertIn("themeBtn", html)

            # Unauthenticated API call must return 401
            with self.assertRaises(urllib.error.HTTPError) as ctx401:
                urllib.request.urlopen(f"{base}/api/stats")
            self.assertEqual(ctx401.exception.code, 401)

            # Authenticated stats exposes LAN & read-only flags
            req_stats = urllib.request.Request(
                f"{base}/api/stats",
                headers={"X-OmniVault-Token": "lan-secret-123"},
            )
            stats = json.loads(urllib.request.urlopen(req_stats).read())
            self.assertTrue(stats["lan_enabled"])
            self.assertTrue(stats["read_only"])
            self.assertTrue(stats["auth_required"])

            # Authenticated search & /api/view streams active file cleanly
            req_search = urllib.request.Request(
                f"{base}/api/search?q=notes.md&mode=meta",
                headers={"X-OmniVault-Token": "lan-secret-123"},
            )
            res = json.loads(urllib.request.urlopen(req_search).read())
            self.assertEqual(len(res["items"]), 1)
            fid = res["items"][0]["id"]

            view_resp = urllib.request.urlopen(
                f"{base}/api/view?file_id={fid}&token=lan-secret-123"
            ).read().decode("utf-8")
            self.assertIn("FTS5 full-text search validation", view_resp)

            # Read-only mode blocks mutating POST endpoints with 403
            req_post = urllib.request.Request(
                f"{base}/api/tag",
                data=json.dumps({"file_id": fid, "tag": "blocked", "action": "add"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-OmniVault-Token": "lan-secret-123",
                },
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx403:
                urllib.request.urlopen(req_post)
            self.assertEqual(ctx403.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_tiles_pagination_multikey_live_refresh_and_local_save_block(self) -> None:
        # Seed 12 markdown docs with varying multi-key overlap: tax + 2025 + invoice
        for i in range(1, 13):
            p = self.src / f"doc_{i:02d}.md"
            if i == 1:
                p.write_text("Annual tax filing 2025 invoice summary for company.")
            elif i == 2:
                p.write_text("Annual tax summary for 2025 only.")
            else:
                p.write_text(f"General ledger entry #{i} mentioning 2025 archive.")
            _backdate(p)

        self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self._run_ov("index", "--db", str(self.db_path))

        from unittest import mock

        def _failing_launcher(_path: Path) -> None:
            raise RuntimeError("No display available")

        server = create_server(
            self.db_path,
            self.config,
            host="127.0.0.1",
            port=0,
            launcher=_failing_launcher,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            self.assertIn("tileFtsCount", html)
            self.assertIn('<option value="10">10 / page</option>', html)
            self.assertIn("syncBtn", html)

            # Local client must expose is_local_client=True and block ?download=1 (Save)
            stats = json.loads(urllib.request.urlopen(f"{base}/api/stats").read())
            self.assertTrue(stats["is_local_client"])
            self.assertTrue(stats["revision"])

            # Multi-key `tax+2025+invoice` returns full match (doc_01) FIRST, plus partial key matches (doc_02..doc_12)
            # and supports pagination 10 / page
            res_p1 = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=tax%2B2025%2Binvoice&mode=all&tile=all&page=1&page_size=10"
                ).read()
            )
            self.assertEqual(res_p1["total"], 12)
            self.assertEqual(res_p1["total_pages"], 2)
            self.assertEqual(len(res_p1["items"]), 10)
            self.assertEqual(res_p1["keys"], ["tax", "2025", "invoice"])
            self.assertGreaterEqual(res_p1["tile_counts"]["fts"], 12)
            self.assertEqual(res_p1["items"][0]["filename"], "doc_01.md")
            self.assertEqual(res_p1["items"][0]["matched_keys"], ["tax", "2025", "invoice"])
            self.assertEqual(res_p1["items"][1]["filename"], "doc_02.md")
            self.assertEqual(res_p1["items"][1]["matched_keys"], ["tax", "2025"])

            res_p2 = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=tax%2B2025%2Binvoice&mode=all&tile=all&page=2&page_size=10"
                ).read()
            )
            self.assertEqual(len(res_p2["items"]), 2)

            first_id = res_p1["items"][0]["id"]
            first_path = Path(res_p1["items"][0]["current_path"])

            # Localhost Save (?download=1) must return 403 to prevent duplicate downloads
            with self.assertRaises(urllib.error.HTTPError) as ctx_save:
                urllib.request.urlopen(f"{base}/api/view?file_id={first_id}&download=1")
            self.assertEqual(ctx_save.exception.code, 403)

            # Inline View still succeeds cleanly on localhost
            inline_body = urllib.request.urlopen(
                f"{base}/api/view?file_id={first_id}"
            ).read().decode("utf-8")
            self.assertIn("Annual tax filing 2025 invoice", inline_body)

            # Failing launcher surfaces clear 500 error instead of silent fake success
            req_open = urllib.request.Request(
                f"{base}/api/open",
                data=json.dumps({"file_id": first_id}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_open:
                urllib.request.urlopen(req_open)
            self.assertEqual(ctx_open.exception.code, 500)

            # Delete file externally from disk -> live search & /api/refresh immediately reflect removal
            first_path.unlink()
            req_ref = urllib.request.Request(
                f"{base}/api/refresh",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ref_res = json.loads(urllib.request.urlopen(req_ref).read())
            self.assertEqual(ref_res["missing_removed"], 1)

            res_after = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=doc_01.md&mode=all"
                ).read()
            )
            self.assertEqual(res_after["total"], 0)
            stats_after = json.loads(urllib.request.urlopen(f"{base}/api/stats").read())
            self.assertEqual(stats_after["active_count"], 11)
            self.assertNotEqual(stats_after["revision"], stats["revision"])

            # Remote non-local client CAN download via ?download=1
            with mock.patch("omnivault.ui.web.ExplorerHandler._is_local_client", return_value=False):
                second_id = res_p1["items"][1]["id"]
                remote_dl = urllib.request.urlopen(
                    f"{base}/api/view?file_id={second_id}&download=1"
                ).read().decode("utf-8")
                self.assertIn("Annual tax summary", remote_dl)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_weighted_relevance_most_relevant_first_and_regex_search(self) -> None:
        from omnivault.ui.web import create_server

        # Exact filename + strong content match should outrank folder/weak body match
        sub = self.src / "reports" / "archive_bucket"
        sub.mkdir(parents=True, exist_ok=True)
        weak_folder = sub / "misc_notes.md"
        weak_folder.write_text("General quarterly summary without target phrase.\n", encoding="utf-8")
        exact_file = self.src / "medical_report.md"
        exact_file.write_text(
            "Medical report clinical diagnostic summary for patient ID INV-2025-8841.\n",
            encoding="utf-8",
        )
        body_regex = self.src / "clinic_ledger.md"
        body_regex.write_text(
            "Billing ledger item: code INV-2024-9902 cleared on 2024-11-10.\n",
            encoding="utf-8",
        )
        for p in (weak_folder, exact_file, body_regex):
            _backdate(p)

        rc_s, _ = self._run_ov("scan", "--apply", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc_s, 0)
        rc_i, _ = self._run_ov("index", "--db", str(self.db_path))
        self.assertEqual(rc_i, 0)

        # CLI regex (`ov find --regex`) finds both INV-2024 and INV-2025 docs cleanly
        rc_rx, out_rx = self._run_ov(
            "find", "--regex", r"INV-202[45]-\d{4}", "--db", str(self.db_path)
        )
        self.assertEqual(rc_rx, 0)
        self.assertIn("medical_report.md", out_rx)
        self.assertIn("clinic_ledger.md", out_rx)
        self.assertIn("snippet:", out_rx)

        server = create_server(self.db_path, self.config, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            self.assertIn('id="regexBtn"', html)

            # 1) Relevance ranking: exact `medical_report.md` must rank strictly #1 above folder match
            rel_res = json.loads(
                urllib.request.urlopen(f"{base}/api/search?q=medical%2Breport&mode=all").read()
            )
            self.assertGreaterEqual(rel_res["total"], 2)
            self.assertEqual(rel_res["items"][0]["filename"], "medical_report.md")
            self.assertIn("relevance_score", rel_res["items"][0])
            self.assertGreater(
                rel_res["items"][0]["relevance_score"],
                rel_res["items"][1]["relevance_score"],
            )

            # 2) Auto-detected `/pattern/i` regex search in unified search
            rx_slash = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=" + urllib.parse.quote("/INV-202[45]-\\d{4}/i") + "&mode=all"
                ).read()
            )
            self.assertTrue(rx_slash["regex"])
            self.assertEqual(rx_slash["total"], 2)
            self.assertTrue(all("regex" in it["match_types"] for it in rx_slash["items"]))
            self.assertTrue(any("[[" in (it.get("snippet") or "") for it in rx_slash["items"]))

            # 3) Explicit `regex=1` parameter + invalid regex returns error cleanly
            rx_flag = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=" + urllib.parse.quote(r"^(medical|clinic)_.*\.md$") + "&regex=1&mode=all"
                ).read()
            )
            self.assertEqual({it["filename"] for it in rx_flag["items"]}, {"medical_report.md", "clinic_ledger.md"})

            rx_bad = json.loads(
                urllib.request.urlopen(
                    f"{base}/api/search?q=" + urllib.parse.quote("[unclosed") + "&regex=1&mode=all"
                ).read()
            )
            self.assertEqual(rx_bad["total"], 0)
            self.assertTrue(rx_bad["regex_error"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()


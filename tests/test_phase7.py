#!/usr/bin/env python3
"""Phase 7 tests: Ollama semantic search, AI tag suggestions, near-duplicates, and offline fallback."""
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
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from omnivault import cli


def _backdate(path: Path, seconds_ago: int = 3600) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


class _FakeOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            self._send(
                HTTPStatus.OK,
                {"models": [{"name": "nomic-embed-text:latest"}, {"name": "llama3.2:latest"}]},
            )
            return
        self._send(HTTPStatus.NOT_FOUND, {})

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        if self.path == "/api/embed":
            txt = str(body.get("input", "")).lower()
            if "memory" in txt or "distributed" in txt or "gpu" in txt:
                vec = [0.95, 0.30, 0.05] if "v2" not in txt else [0.94, 0.33, 0.06]
            else:
                vec = [0.05, 0.10, 0.98]
            self._send(HTTPStatus.OK, {"embeddings": [vec]})
            return
        if self.path == "/api/generate":
            self._send(
                HTTPStatus.OK,
                {
                    "response": json.dumps(
                        {
                            "tags": ["distributed-systems", "gpu-memory"],
                            "suggested_para": "03_Resources",
                            "confidence": 0.91,
                        }
                    )
                },
            )
            return
        self._send(HTTPStatus.NOT_FOUND, {})


class OmniVaultPhase7Tests(unittest.TestCase):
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

    def _seed_files(self) -> None:
        p1 = self.src / "memory_paper_v1.md"
        p2 = self.src / "memory_paper_v2.md"
        p3 = self.src / "sambar_recipe.md"
        p1.write_text("Distributed memory tuning for large GPU clusters.")
        p2.write_text("Distributed memory tuning v2 for multi-node GPU clusters.")
        p3.write_text("Traditional South Indian tamarind lentil stew recipe.")
        for p in (p1, p2, p3):
            _backdate(p)
        rc, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc, 0)
        rc_i, _ = self._run_ov("index", "--db", str(self.db_path))
        self.assertEqual(rc_i, 0)

    def test_graceful_degradation_when_ollama_is_stopped(self) -> None:
        self._seed_files()
        dead_host = "http://127.0.0.1:1"

        rc_st, out_st = self._run_ov("ai", "status", "--host", dead_host, "--db", str(self.db_path))
        self.assertEqual(rc_st, 0)
        self.assertIn("Ollama available: False", out_st)

        rc_em, out_em = self._run_ov("ai", "embed", "--host", dead_host, "--db", str(self.db_path))
        self.assertEqual(rc_em, 0)
        self.assertIn("skipping embeddings gracefully", out_em)

        rc_tg, out_tg = self._run_ov("ai", "tag", "--host", dead_host, "--db", str(self.db_path))
        self.assertEqual(rc_tg, 0)
        self.assertIn("core functions unaffected", out_tg)

        # Core FTS5 search continues working normally when Ollama is stopped
        rc_fts, out_fts = self._run_ov("find", "--text", "GPU clusters", "--db", str(self.db_path))
        self.assertEqual(rc_fts, 0)
        self.assertIn("memory_paper_v1.md", out_fts)

    def test_semantic_search_near_duplicates_and_ai_tag_suggestions(self) -> None:
        self._seed_files()
        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host = f"http://127.0.0.1:{port}"
        try:
            rc_st, out_st = self._run_ov("ai", "status", "--host", host, "--db", str(self.db_path))
            self.assertEqual(rc_st, 0)
            self.assertIn("Ollama available: True", out_st)

            # Batch --limit must advance to next un-embedded file instead of re-scanning cached top-N
            rc_e1a, out_e1a = self._run_ov("ai", "embed", "--host", host, "--limit", "2", "--db", str(self.db_path))
            self.assertEqual(rc_e1a, 0)
            self.assertIn("scanned=2, embedded=2, skipped_cached=0", out_e1a)

            rc_e1, out_e1 = self._run_ov("ai", "embed", "--host", host, "--limit", "2", "--db", str(self.db_path))
            self.assertEqual(rc_e1, 0)
            self.assertIn("scanned=2, embedded=1, skipped_cached=1", out_e1)

            # Second embed run hits cache completely
            rc_e2, out_e2 = self._run_ov("ai", "embed", "--host", host, "--db", str(self.db_path))
            self.assertEqual(rc_e2, 0)
            self.assertIn("embedded=0, skipped_cached=3", out_e2)

            # Semantic search ranks memory papers ahead of sambar_recipe
            rc_s, out_s = self._run_ov(
                "find", "--semantic", "that paper on distributed memory tuning",
                "--ollama-host", host, "--min-score", "0.5", "--db", str(self.db_path),
            )
            self.assertEqual(rc_s, 0)
            self.assertIn("[AI suggestion]", out_s)
            self.assertIn("memory_paper_v1.md", out_s)
            self.assertNotIn("sambar_recipe.md", out_s)

            # Near-duplicate advisory suggestions leave both files active on disk
            rc_nd, out_nd = self._run_ov(
                "duplicates", "--semantic", "--threshold", "0.95", "--db", str(self.db_path)
            )
            self.assertEqual(rc_nd, 0)
            self.assertIn("Near-Duplicate AI Suggestions", out_nd)
            self.assertIn("memory_paper_v1.md", out_nd)
            self.assertIn("memory_paper_v2.md", out_nd)

            # AI tag suggestions stay in `ai_suggestions` until accepted
            rc_t, out_t = self._run_ov(
                "ai", "tag", "--host", host, "--limit", "1", "--db", str(self.db_path)
            )
            self.assertEqual(rc_t, 0)
            self.assertIn("[AI SUGGESTION]", out_t)
            self.assertIn("distributed-systems", out_t)

            conn = sqlite3.connect(self.db_path)
            user_tags_before = conn.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0]
            sugg_id = conn.execute(
                "SELECT id FROM ai_suggestions WHERE suggestion_type='tag' AND value='distributed-systems'"
            ).fetchone()[0]
            conn.close()
            self.assertEqual(user_tags_before, 0)

            rc_acc, _ = self._run_ov("ai", "accept", str(sugg_id), "--db", str(self.db_path))
            self.assertEqual(rc_acc, 0)
            conn = sqlite3.connect(self.db_path)
            user_tags_after = conn.execute("SELECT COUNT(*) FROM file_tags").fetchone()[0]
            conn.close()
            self.assertEqual(user_tags_after, 1)

            # Re-running ai tag skips already-suggested files cleanly
            rc_t2, out_t2 = self._run_ov(
                "ai", "tag", "--host", host, "--limit", "5", "--db", str(self.db_path)
            )
            self.assertEqual(rc_t2, 0)
            self.assertNotIn("memory_paper_v1.md", out_t2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_eligible_ai_categories_and_lifecycle_sync_on_quarantine_and_delete(self) -> None:
        doc = self.src / "architecture.md"
        doc.write_text("Distributed system design notes")
        img = self.src / "photo.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        for p in (doc, img):
            _backdate(p)

        rc_s, _ = self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self.assertEqual(rc_s, 0)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host = f"http://127.0.0.1:{port}"
        try:
            # Default `ai sync` processes Documents (.md) and skips Images (.png)
            rc_sync1, out_sync1 = self._run_ov(
                "ai", "sync", "--config", str(self.cfg_path), "--db", str(self.db_path), "--host", host
            )
            self.assertEqual(rc_sync1, 0)
            self.assertIn("scanned=1, embedded=1", out_sync1)

            conn = sqlite3.connect(self.db_path)
            emb_cnt = conn.execute("SELECT COUNT(*) FROM file_embeddings").fetchone()[0]
            doc_row = conn.execute(
                "SELECT id, current_path FROM files WHERE original_filename='architecture.md'"
            ).fetchone()
            conn.close()
            self.assertEqual(emb_cnt, 1)

            # Add a second doc via scan and confirm incremental sync picks only it up
            doc2 = self.src / "budget.csv"
            doc2.write_text("month,cost\njan,100\n")
            _backdate(doc2)
            self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")

            # Quarantine architecture.md -> removes it from FTS5 and embeddings cleanly
            from omnivault.core.deduplicator import quarantine_active_file
            conn_q = sqlite3.connect(self.db_path)
            conn_q.row_factory = sqlite3.Row
            qres = quarantine_active_file(
                conn_q, json.loads(self.cfg_path.read_text()), int(doc_row[0]), apply=True
            )
            conn_q.close()
            self.assertTrue(qres["applied"])

            # Run ai sync: new budget.csv (Spreadsheets) gets FTS5+embedded; quarantined doc stays purged
            rc_sync2, out_sync2 = self._run_ov(
                "ai", "sync", "--config", str(self.cfg_path), "--db", str(self.db_path), "--host", host
            )
            self.assertEqual(rc_sync2, 0)
            self.assertIn("fts(indexed=1", out_sync2)

            conn2 = sqlite3.connect(self.db_path)
            rows_emb = conn2.execute(
                "SELECT f.original_filename FROM file_embeddings fe JOIN files f ON f.id=fe.file_id"
            ).fetchall()
            fts_doc1 = conn2.execute("SELECT COUNT(*) FROM file_fts WHERE file_id=?", (doc_row[0],)).fetchone()[0]
            budget_path = Path(
                conn2.execute("SELECT current_path FROM files WHERE original_filename='budget.csv'").fetchone()[0]
            )
            conn2.close()
            self.assertEqual([r[0] for r in rows_emb], ["budget.csv"])
            self.assertEqual(fts_doc1, 0)

            # Delete budget.csv directly off disk -> `ai sync` marks deleted_missing & purges FTS5+embeddings
            budget_path.unlink()
            rc_sync3, out_sync3 = self._run_ov(
                "ai", "sync", "--config", str(self.cfg_path), "--db", str(self.db_path), "--host", host
            )
            self.assertEqual(rc_sync3, 0)
            self.assertIn("missing_purged=1", out_sync3)

            conn3 = sqlite3.connect(self.db_path)
            self.assertEqual(conn3.execute("SELECT COUNT(*) FROM file_embeddings").fetchone()[0], 0)
            self.assertEqual(conn3.execute("SELECT COUNT(*) FROM file_fts").fetchone()[0], 0)
            st_b = conn3.execute("SELECT status FROM files WHERE original_filename='budget.csv'").fetchone()[0]
            conn3.close()
            self.assertEqual(st_b, "deleted_missing")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_topic_graph_connected_components_mst_and_api(self) -> None:
        # 2 distinct clusters + 1 singleton:
        # Cluster A: memory_paper_v1, memory_paper_v2, gpu_cluster_notes (vec ~ [0.95, 0.30, 0.05])
        # Cluster B: sambar_recipe, masala_dosa_recipe (vec ~ [0.05, 0.10, 0.98])
        # Let's include an orthogonal singleton tax_receipt.md!
        files_data = [
            ("memory_paper_v1.md", "Distributed memory tuning for GPU clusters."),
            ("memory_paper_v2.md", "Distributed memory tuning v2 for multi-node GPU clusters."),
            ("gpu_cluster_notes.md", "Memory bandwidth notes on GPU cluster nodes."),
            ("sambar_recipe.md", "Traditional South Indian tamarind lentil stew recipe."),
            ("masala_dosa_recipe.md", "Crispy fermented rice crepe recipe with potato."),
        ]
        for fname, txt in files_data:
            p = self.src / fname
            p.write_text(txt)
            _backdate(p)

        self._run_ov("scan", "--config", str(self.cfg_path), "--db", str(self.db_path), "--apply")
        self._run_ov("index", "--db", str(self.db_path))

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host = f"http://127.0.0.1:{port}"
        try:
            self._run_ov("ai", "embed", "--host", host, "--db", str(self.db_path))

            # CLI `ov ai topics --tree` finds 2 connected components (size 3 and size 2)
            rc_t, out_t = self._run_ov(
                "ai", "topics", "--threshold", "0.85", "--tree", "--db", str(self.db_path)
            )
            self.assertEqual(rc_t, 0)
            self.assertIn("topics=2, clustered=5/5, singletons=0", out_t)
            self.assertIn("[hub]", out_t)

            # Verify MST structure and pure-Python fallback match cleanly
            from omnivault.core.topic_graph import _compute_edges_pure, build_topic_graph

            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            g = build_topic_graph(conn, threshold=0.85, min_cluster_size=2)
            self.assertEqual(g["component_count"], 2)
            sizes = sorted(c["size"] for c in g["components"])
            self.assertEqual(sizes, [2, 3])
            for c in g["components"]:
                tree_edges = [e for e in c["edges"] if e["tree"]]
                self.assertEqual(len(tree_edges), c["size"] - 1)
                self.assertIn("children", c["tree"])

            # Pure Python edge builder gives identical clusters
            pure_edges = _compute_edges_pure(
                [[0.95, 0.30, 0.05], [0.94, 0.33, 0.06], [0.05, 0.10, 0.98]],
                threshold=0.9,
                top_k=4,
            )
            self.assertEqual(len(pure_edges), 1)
            self.assertEqual((pure_edges[0][0], pure_edges[0][1]), (0, 1))
            conn.close()

            # Search-key-driven CLI `ov ai topics -q "recipe"` isolates the recipe topic only
            rc_tq, out_tq = self._run_ov(
                "ai", "topics", "-q", "recipe", "--threshold", "0.85", "--host", host, "--db", str(self.db_path)
            )
            self.assertEqual(rc_tq, 0)
            self.assertIn("topics=1, clustered=2/2", out_tq)

            # Web UI side-by-side Topic Graph panel + /api/topics?q=... query-driven subgraph
            from omnivault.ui.web import create_server
            import urllib.request

            ui_srv = create_server(self.db_path, json.loads(self.cfg_path.read_text()), host="127.0.0.1", port=0)
            ui_port = ui_srv.server_address[1]
            ui_thr = threading.Thread(target=ui_srv.serve_forever, daemon=True)
            ui_thr.start()
            try:
                base = f"http://127.0.0.1:{ui_port}"
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("topicSidePanel", html)
                self.assertIn("layoutBtn", html)
                self.assertIn("topicSvg", html)

                # Empty query -> full 2-cluster overview
                api_g = json.loads(
                    urllib.request.urlopen(f"{base}/api/topics?threshold=0.85&min_size=2").read()
                )
                self.assertEqual(api_g["component_count"], 2)
                self.assertEqual(api_g["clustered_files"], 5)

                # Search-key query `memory+gpu` -> builds topic graph strictly around the 3 GPU/memory docs
                api_q = json.loads(
                    urllib.request.urlopen(f"{base}/api/topics?q=memory%2Bgpu&threshold=0.75&min_size=2").read()
                )
                self.assertEqual(api_q["keys"], ["memory", "gpu"])
                self.assertEqual(api_q["component_count"], 1)
                self.assertEqual(api_q["clustered_files"], 3)
            finally:
                ui_srv.shutdown()
                ui_srv.server_close()
                ui_thr.join(timeout=2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cpu_hnsw_and_precomputed_knn_graph_with_fallback(self) -> None:
        from unittest import mock

        from omnivault.core import knn_index
        from omnivault.core.semantic import semantic_search
        from omnivault.core.topic_graph import build_topic_graph
        from omnivault.db.repository import connect_db, remove_file_from_indexes

        for i in range(4):
            p = self.src / f"gpu_note_{i}.md"
            p.write_text(f"GPU distributed shared memory architecture note {i}\n", encoding="utf-8")
            _backdate(p)
        for i in range(3):
            p = self.src / f"bread_note_{i}.md"
            p.write_text(f"Sourdough bread baking recipe fermentation {i}\n", encoding="utf-8")
            _backdate(p)

        rc_apply, _ = self._run_ov("scan", "--apply", "--config", str(self.cfg_path), "--db", str(self.db_path))
        self.assertEqual(rc_apply, 0)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        port = server.server_address[1]
        host = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            rc_sync, out_sync = self._run_ov(
                "ai", "sync", "--host", host, "--config", str(self.cfg_path), "--db", str(self.db_path)
            )
            self.assertEqual(rc_sync, 0)
            self.assertIn("knn(", out_sync)

            conn = connect_db(self.db_path)
            try:
                # 1) Precomputed file_knn_edges & HNSW sidecar built cleanly on sync
                edge_cnt = conn.execute("SELECT COUNT(*) FROM file_knn_edges").fetchone()[0]
                self.assertGreater(edge_cnt, 0)
                kmeta = knn_index.get_knn_meta(conn)
                self.assertEqual(kmeta.get("stamp"), knn_index.compute_embedding_stamp(conn)[0])

                if knn_index.hnsw_available():
                    idx_p, meta_p = knn_index.resolve_hnsw_paths(self.db_path)
                    self.assertTrue(idx_p.exists())
                    self.assertTrue(meta_p.exists())
                    self.assertEqual(kmeta.get("backend"), "hnswlib")

                # 2) Idempotent second rebuild skips heavy work
                idem = knn_index.rebuild_knn_index(conn)
                self.assertFalse(idem["rebuilt"])

                # 3) Unfiltered semantic_search (HNSW) and fallback when hnswlib unavailable match top items
                res_fast = semantic_search(conn, "distributed memory gpu", host=host, limit=4)
                self.assertEqual(len(res_fast["items"]), 4)
                self.assertTrue(all("gpu_note" in it["filename"] for it in res_fast["items"]))

                with mock.patch.object(knn_index, "_hnswlib", None):
                    res_fallback = semantic_search(conn, "distributed memory gpu", host=host, limit=4)
                self.assertEqual(
                    {it["id"] for it in res_fast["items"]},
                    {it["id"] for it in res_fallback["items"]},
                )

                # 4) Global topic graph slices precomputed file_knn_edges directly
                with mock.patch(
                    "omnivault.core.topic_graph._compute_similarity_edges_blobs",
                    side_effect=AssertionError("Should slice precomputed edges when fresh"),
                ):
                    g = build_topic_graph(conn, threshold=0.85, min_cluster_size=2)
                self.assertEqual(sorted(c["size"] for c in g["components"]), [3, 4])

                # 5) Removing a file from indexes purges its k-NN edges cleanly
                drop_id = res_fast["items"][0]["id"]
                remove_file_from_indexes(conn, drop_id)
                conn.commit()
                left = conn.execute(
                    "SELECT COUNT(*) FROM file_knn_edges WHERE src_file_id = ? OR dst_file_id = ?",
                    (drop_id, drop_id),
                ).fetchone()[0]
                self.assertEqual(left, 0)
            finally:
                conn.close()

            # 6) CLI `ov ai knn --force` & `ov ai status`
            rc_knn, out_knn = self._run_ov("ai", "knn", "--force", "--db", str(self.db_path))
            self.assertEqual(rc_knn, 0)
            self.assertIn("rebuilt=True", out_knn)

            rc_st, out_st = self._run_ov("ai", "status", "--host", host, "--db", str(self.db_path))
            self.assertEqual(rc_st, 0)
            self.assertIn("k-NN Graph Index:", out_st)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()


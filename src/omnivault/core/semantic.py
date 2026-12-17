"""Optional local Ollama embeddings (`nomic-embed-text`) and AI suggestions (`llama3.2`)."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

from omnivault.core.indexer import extract_text, index_active_files
from omnivault.core.knn_index import query_hnsw, rebuild_knn_index
from omnivault.db.repository import (
    cleanup_inactive_indexes,
    decode_vector,
    get_file_by_id,
    get_file_tags,
    get_tags_for_files,
    is_embedding_cached,
    list_file_embeddings,
    load_sqlite_vec,
    matched_keys_in_texts,
    parse_search_keys,
    reconcile_missing_active_files,
    upsert_ai_suggestion,
    upsert_file_embedding,
)

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "llama3.2"
DEFAULT_OLLAMA_KEEP_ALIVE = "30m"
MAX_EMBED_CHARS = 2500
DEFAULT_AI_CATEGORIES: tuple[str, ...] = (
    "Documents",
    "Presentations",
    "Spreadsheets",
    "Development",
)


class OllamaUnavailableError(RuntimeError):
    """Raised when local Ollama daemon is unreachable or stops responding."""


def _post_json(url: str, payload: dict, *, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OllamaUnavailableError(f"Ollama request failed ({url}): {exc}") from exc


def check_ollama_health(
    host: str = DEFAULT_OLLAMA_HOST, *, timeout: float = 2.0
) -> dict:
    """Check whether local Ollama is running and list available models."""
    base = host.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return {"available": True, "host": base, "models": models}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"available": False, "host": base, "models": [], "error": str(exc)}


def embed_text(
    text: str,
    *,
    model: str = DEFAULT_EMBED_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    keep_alive: str | int | None = DEFAULT_OLLAMA_KEEP_ALIVE,
    timeout: float = 30.0,
) -> list[float]:
    """Request an embedding vector from local Ollama."""
    base = host.rstrip("/")
    snippet = text[:MAX_EMBED_CHARS].strip()
    if not snippet:
        raise ValueError("Cannot embed empty text")

    try:
        payload_v2: dict = {"model": model, "input": snippet}
        if keep_alive is not None:
            payload_v2["keep_alive"] = keep_alive
        data = _post_json(
            f"{base}/api/embed",
            payload_v2,
            timeout=timeout,
        )
        embeddings = data.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [float(x) for x in embeddings[0]]
        if isinstance(data.get("embedding"), list):
            return [float(x) for x in data["embedding"]]
    except OllamaUnavailableError as exc:
        # Fallback for older Ollama servers supporting only /api/embeddings
        if "404" not in str(exc):
            raise
        payload_v1: dict = {"model": model, "prompt": snippet}
        if keep_alive is not None:
            payload_v1["keep_alive"] = keep_alive
        data = _post_json(
            f"{base}/api/embeddings",
            payload_v1,
            timeout=timeout,
        )
        if isinstance(data.get("embedding"), list):
            return [float(x) for x in data["embedding"]]
        raise

    raise OllamaUnavailableError("Ollama embed response missing vector")


def generate_json(
    prompt: str,
    *,
    model: str = DEFAULT_CHAT_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = 45.0,
) -> dict:
    """Request structured JSON suggestions from local Ollama."""
    base = host.rstrip("/")
    data = _post_json(
        f"{base}/api/generate",
        {"model": model, "prompt": prompt, "format": "json", "stream": False},
        timeout=timeout,
    )
    raw = data.get("response", "").strip()
    if not raw:
        raise OllamaUnavailableError("Empty response from Ollama generate endpoint")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OllamaUnavailableError(f"Non-JSON response from Ollama: {exc}") from exc


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1, 1] between two equal-length vectors."""
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def resolve_ai_categories(
    config: dict | None = None,
    *,
    category: str | None = None,
    all_categories: bool = False,
) -> tuple[str, ...] | None:
    """Resolve eligible categories for AI embedding/tagging (None means unfiltered)."""
    if category:
        return (category,)
    if all_categories:
        return None
    if config and config.get("ai_categories"):
        return tuple(str(c) for c in config["ai_categories"] if str(c).strip())
    return DEFAULT_AI_CATEGORIES


def _load_fts_preview_cache(conn: sqlite3.Connection) -> dict[int, tuple[str, str, str]]:
    """Preload (filename, category, preview) once to avoid O(N*M) UNINDEXED file_fts lookups."""
    cache: dict[int, tuple[str, str, str]] = {}
    for row in conn.execute(
        "SELECT file_id, filename, category, SUBSTR(content, 1, ?) AS snippet FROM file_fts",
        (MAX_EMBED_CHARS,),
    ):
        fid = int(row["file_id"])
        cache[fid] = (str(row["filename"] or ""), str(row["category"] or ""), str(row["snippet"] or ""))
    return cache


def _get_text_for_file(
    conn: sqlite3.Connection,
    file_row: sqlite3.Row,
    fts_cache: dict[int, tuple[str, str, str]] | None = None,
) -> str:
    fid = int(file_row["id"])
    if fts_cache is not None:
        cached = fts_cache.get(fid)
        if cached and cached[2].strip():
            return f"{cached[0]}\nCategory: {cached[1]}\n{cached[2]}"
    else:
        has_meta = conn.execute(
            "SELECT 1 FROM file_content_meta WHERE file_id = ?", (fid,)
        ).fetchone()
        if has_meta:
            fts_row = conn.execute(
                "SELECT filename, category, SUBSTR(content, 1, ?) AS snippet FROM file_fts WHERE file_id = ?",
                (MAX_EMBED_CHARS, fid),
            ).fetchone()
            if fts_row and (fts_row["snippet"] or "").strip():
                return f"{fts_row['filename']}\nCategory: {fts_row['category']}\n{fts_row['snippet']}"

    p = Path(file_row["current_path"])
    if p.exists() and p.is_file():
        try:
            extracted = extract_text(p)
            if extracted and extracted[0].strip():
                return f"{file_row['original_filename']}\n{extracted[0][:MAX_EMBED_CHARS]}"
        except Exception:
            pass
    return f"{file_row['original_filename']} {file_row['category']} {file_row['source_label'] or ''}"


def embed_indexed_files(
    conn: sqlite3.Connection,
    *,
    model: str = DEFAULT_EMBED_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    category: str | None = None,
    categories: Sequence[str] | None = DEFAULT_AI_CATEGORIES,
    include_all_categories: bool = False,
    limit: int | None = None,
    reembed: bool = False,
) -> dict:
    """Generate and cache local embeddings for eligible active/FTS-indexed files via Ollama."""
    t0 = time.monotonic()
    cleanup_inactive_indexes(conn)
    vec_loaded = load_sqlite_vec(conn)
    clauses = ["status = 'active'"]
    params: list[object] = []
    if category:
        clauses.append("LOWER(category) = LOWER(?)")
        params.append(category)
    elif not include_all_categories and categories:
        placeholders = ", ".join("LOWER(?)" for _ in categories)
        clauses.append(f"LOWER(category) IN ({placeholders})")
        params.extend(categories)

    if reembed:
        order_clause = (
            "ORDER BY EXISTS (SELECT 1 FROM file_content_meta fcm WHERE fcm.file_id = files.id) DESC, id DESC"
        )
    else:
        order_clause = (
            "ORDER BY EXISTS ("
            "SELECT 1 FROM file_embeddings fe "
            "WHERE fe.file_id = files.id AND fe.model = ? "
            "AND fe.size_bytes = files.size_bytes AND ABS(fe.mtime - files.mtime) < 1e-6"
            ") ASC, EXISTS (SELECT 1 FROM file_content_meta fcm WHERE fcm.file_id = files.id) DESC, id DESC"
        )
        params.append(model)

    sql = (
        f"SELECT id, original_filename, current_path, category, source_label, size_bytes, mtime "
        f"FROM files WHERE {' AND '.join(clauses)} "
        f"{order_clause}"
    )
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    fts_cache = _load_fts_preview_cache(conn)

    stats = {
        "available": True,
        "sqlite_vec": vec_loaded,
        "model": model,
        "categories": list(categories) if (not category and not include_all_categories and categories) else ([category] if category else ["ALL"]),
        "scanned": len(rows),
        "embedded": 0,
        "skipped_cached": 0,
        "errors": 0,
    }

    for row in rows:
        fid = int(row["id"])
        sz = int(row["size_bytes"])
        mtime = float(row["mtime"])
        p = Path(row["current_path"])
        if not p.exists():
            continue
        if not reembed and is_embedding_cached(conn, fid, model, sz, mtime):
            stats["skipped_cached"] += 1
            continue

        text = _get_text_for_file(conn, row, fts_cache=fts_cache)
        try:
            vec = embed_text(text, model=model, host=host)
        except OllamaUnavailableError as exc:
            stats["available"] = False
            stats["error"] = str(exc)
            break
        except Exception:
            stats["errors"] += 1
            continue

        upsert_file_embedding(
            conn, file_id=fid, model=model, vector=vec, size_bytes=sz, mtime=mtime
        )
        stats["embedded"] += 1
        if stats["embedded"] % 10 == 0:
            conn.commit()

    conn.commit()
    stats["elapsed"] = time.monotonic() - t0
    return stats


_CACHE_LOCK = threading.Lock()
_EMBED_MATRIX_CACHE: dict[tuple[str, int, int, str, int, int, str], dict] = {}


def _db_identity(conn: sqlite3.Connection) -> str:
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        if rows:
            return str(rows[0][2] or ":memory:")
    except sqlite3.Error:
        pass
    return ":memory:"


def _build_semantic_item(
    row: dict | sqlite3.Row,
    score: float,
    row_tags: list[str],
    keys: list[str],
) -> dict:
    fid = int(row["id"])
    mkeys = matched_keys_in_texts(
        keys,
        row["original_filename"],
        row["current_path"],
        row["category"],
        row["source_label"],
        " ".join(row_tags),
    )
    return {
        "id": fid,
        "filename": row["original_filename"],
        "current_path": row["current_path"],
        "category": row["category"],
        "source_label": row["source_label"],
        "size_bytes": int(row["size_bytes"]),
        "mtime": float(row["mtime"] or 0.0) if ("mtime" in row.keys() if hasattr(row, "keys") else "mtime" in row) else 0.0,
        "status": row["status"],
        "sha256": row["sha256"],
        "first_seen": row["first_seen"],
        "similarity": round(score, 4),
        "is_suggestion": True,
        "tags": row_tags,
        "matched_keys": mkeys,
        "total_keys": len(keys),
        "snippet": f"[AI similarity={score:.3f} via {row['model']}]",
    }


def _get_numpy_embeddings(conn: sqlite3.Connection, *, category: str | None) -> dict | None:
    """Return cached normalized float32 embedding matrix & metadata rows for NumPy scoring."""
    if _np is None:
        return None
    stats = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(embedded_at), ''), COALESCE(MAX(file_id), 0) FROM file_embeddings"
    ).fetchone()
    emb_cnt = int(stats[0]) if stats else 0
    if emb_cnt == 0:
        return {"rows": [], "mat": None, "dim": 0, "mixed": []}
    max_at = str(stats[1] or "")
    max_fid = int(stats[2] or 0)
    act_row = conn.execute("SELECT COUNT(*) FROM files WHERE status = 'active'").fetchone()
    act_cnt = int(act_row[0] or 0) if act_row else 0
    ev_row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()
    max_ev = int(ev_row[0] or 0) if ev_row else 0
    ckey = (_db_identity(conn), emb_cnt, act_cnt, max_at, max_fid, max_ev, (category or "").lower())

    with _CACHE_LOCK:
        cached = _EMBED_MATRIX_CACHE.get(ckey)
    if cached is not None:
        return cached

    raw_rows = list_file_embeddings(conn, category=category)
    if not raw_rows:
        payload = {"rows": [], "mat": None, "dim": 0, "mixed": []}
        with _CACHE_LOCK:
            _EMBED_MATRIX_CACHE[ckey] = payload
        return payload

    dim_counts: dict[int, int] = {}
    for r in raw_rows:
        d = int(r["dims"] or 0)
        if d > 0:
            dim_counts[d] = dim_counts.get(d, 0) + 1
    dom_dim = max(dim_counts, key=lambda d: dim_counts[d]) if dim_counts else 0

    meta_rows: list[dict] = []
    vec_arrays: list = []
    mixed: list[tuple[dict, list[float]]] = []

    for r in raw_rows:
        meta = {
            "id": int(r["id"]),
            "original_filename": r["original_filename"],
            "current_path": r["current_path"],
            "category": r["category"],
            "source_label": r["source_label"],
            "size_bytes": int(r["size_bytes"]),
            "mtime": float(r["mtime"] or 0.0),
            "status": r["status"],
            "sha256": r["sha256"],
            "first_seen": r["first_seen"],
            "model": r["model"],
        }
        blob = r["vector_blob"]
        if dom_dim > 0 and blob and len(blob) == dom_dim * 4:
            meta_rows.append(meta)
            vec_arrays.append(_np.frombuffer(blob, dtype="<f4"))
        else:
            vec = decode_vector(blob)
            if vec:
                mixed.append((meta, vec))

    mat_norm = None
    if vec_arrays:
        mat = _np.vstack(vec_arrays).astype(_np.float32, copy=False)
        norms = _np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat_norm = mat / norms

    payload = {"rows": meta_rows, "mat": mat_norm, "dim": dom_dim, "mixed": mixed}
    with _CACHE_LOCK:
        if len(_EMBED_MATRIX_CACHE) >= 8:
            _EMBED_MATRIX_CACHE.clear()
        _EMBED_MATRIX_CACHE[ckey] = payload
    return payload


def semantic_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    model: str = DEFAULT_EMBED_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    category: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
    limit: int = 10,
    min_score: float = 0.15,
) -> dict:
    """Rank embedded files by cosine similarity against `query` (supports key1+key2+key3)."""
    keys = parse_search_keys(query)
    normalized_query = " ".join(keys) if keys else query.strip()

    # Fast HNSW path when no category/source/tag filter restricts the full-vault index
    if category is None and source_label is None and tag is None:
        cnt_row = conn.execute(
            "SELECT COUNT(*) FROM file_embeddings fe "
            "JOIN files f ON f.id = fe.file_id WHERE f.status = 'active'"
        ).fetchone()
        act_emb_cnt = int(cnt_row[0] or 0) if cnt_row else 0
        if act_emb_cnt == 0:
            return {"available": True, "items": [], "embedded_count": 0}
        try:
            q_vec = embed_text(normalized_query, model=model, host=host)
        except OllamaUnavailableError as exc:
            return {"available": False, "items": [], "embedded_count": act_emb_cnt, "error": str(exc)}

        hnsw_hits = query_hnsw(conn, q_vec, top_k=limit, min_score=min_score)
        if hnsw_hits is not None:
            if not hnsw_hits:
                return {"available": True, "items": [], "embedded_count": act_emb_cnt}
            hit_fids = [fid for fid, _ in hnsw_hits]
            ph = ", ".join("?" for _ in hit_fids)
            meta_by_id = {
                int(r["id"]): r
                for r in conn.execute(
                    f"SELECT f.id, f.sha256, f.original_filename, f.current_path, f.original_path, "
                    f"f.size_bytes, f.mtime, f.category, f.source_label, f.status, f.first_seen, fe.model "
                    f"FROM file_embeddings fe JOIN files f ON f.id = fe.file_id "
                    f"WHERE f.status = 'active' AND f.id IN ({ph})",
                    hit_fids,
                ).fetchall()
            }
            tag_map = get_tags_for_files(conn, hit_fids)
            items = [
                _build_semantic_item(meta_by_id[fid], score, tag_map.get(fid, []), keys)
                for fid, score in hnsw_hits
                if fid in meta_by_id
            ]
            return {"available": True, "items": items, "embedded_count": act_emb_cnt}
    else:
        q_vec = None

    np_bundle = _get_numpy_embeddings(conn, category=category)
    if np_bundle is not None:
        rows_count = len(np_bundle["rows"]) + len(np_bundle["mixed"])
        if rows_count == 0:
            return {"available": True, "items": [], "embedded_count": 0}
        if q_vec is None:
            try:
                q_vec = embed_text(normalized_query, model=model, host=host)
            except OllamaUnavailableError as exc:
                return {"available": False, "items": [], "embedded_count": rows_count, "error": str(exc)}

        tag_map_all = get_tags_for_files(conn) if tag else None
        tag_lower = tag.lower() if tag else ""
        src_lower = source_label.lower() if source_label else ""

        scored: list[tuple[float, dict]] = []
        mat = np_bundle["mat"]
        if mat is not None and np_bundle["dim"] == len(q_vec):
            qv = _np.asarray(q_vec, dtype=_np.float32)
            qn = float(_np.linalg.norm(qv))
            if qn > 0:
                qv = qv / qn
            sims = mat @ qv
            idx_hits = _np.where(sims >= min_score)[0]
            if len(idx_hits) > 0:
                hit_scores = sims[idx_hits]
                order = _np.argsort(-hit_scores)
                meta_rows = np_bundle["rows"]
                for pos in order:
                    idx = int(idx_hits[int(pos)])
                    score = float(hit_scores[int(pos)])
                    row = meta_rows[idx]
                    if src_lower and (row["source_label"] or "").lower() != src_lower:
                        continue
                    if tag_map_all is not None:
                        rtags = tag_map_all.get(int(row["id"]), [])
                        if tag_lower not in {t.lower() for t in rtags}:
                            continue
                    scored.append((score, row))
                    if len(scored) >= limit and not np_bundle["mixed"]:
                        break

        for row, vec in np_bundle["mixed"]:
            if len(vec) != len(q_vec):
                continue
            if src_lower and (row["source_label"] or "").lower() != src_lower:
                continue
            if tag_map_all is not None:
                rtags = tag_map_all.get(int(row["id"]), [])
                if tag_lower not in {t.lower() for t in rtags}:
                    continue
            score = cosine_similarity(q_vec, vec)
            if score >= min_score:
                scored.append((score, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_pairs = scored[:limit]
        top_tag_map = (
            tag_map_all
            if tag_map_all is not None
            else get_tags_for_files(conn, [int(r["id"]) for _, r in top_pairs])
        )
        items = [
            _build_semantic_item(row, score, top_tag_map.get(int(row["id"]), []), keys)
            for score, row in top_pairs
        ]
        return {"available": True, "items": items, "embedded_count": rows_count}

    # Pure-Python fallback when numpy is unavailable
    rows = list_file_embeddings(conn, category=category)
    if not rows:
        return {"available": True, "items": [], "embedded_count": 0}

    if q_vec is None:
        try:
            q_vec = embed_text(normalized_query, model=model, host=host)
        except OllamaUnavailableError as exc:
            return {"available": False, "items": [], "embedded_count": len(rows), "error": str(exc)}

    tag_map_all = get_tags_for_files(conn) if tag else None
    tag_lower = tag.lower() if tag else ""
    src_lower = source_label.lower() if source_label else ""

    scored_py: list[tuple[float, sqlite3.Row]] = []
    for row in rows:
        if src_lower and (row["source_label"] or "").lower() != src_lower:
            continue
        if tag_map_all is not None:
            rtags = tag_map_all.get(int(row["id"]), [])
            if tag_lower not in {t.lower() for t in rtags}:
                continue
        vec = decode_vector(row["vector_blob"])
        if len(vec) != len(q_vec):
            continue
        score = cosine_similarity(q_vec, vec)
        if score >= min_score:
            scored_py.append((score, row))

    scored_py.sort(key=lambda pair: pair[0], reverse=True)
    top_py = scored_py[:limit]
    top_tag_map = (
        tag_map_all
        if tag_map_all is not None
        else get_tags_for_files(conn, [int(r["id"]) for _, r in top_py])
    )
    items = [
        _build_semantic_item(row, score, top_tag_map.get(int(row["id"]), []), keys)
        for score, row in top_py
    ]
    return {"available": True, "items": items, "embedded_count": len(rows)}


def find_near_duplicates(
    conn: sqlite3.Connection,
    *,
    threshold: float = 0.92,
    category: str | None = None,
    limit: int = 25,
) -> list[dict]:
    """Identify near-duplicate active files (distinct SHA-256) as advisory suggestions."""
    rows = list_file_embeddings(conn, category=category)
    decoded = [
        (r, decode_vector(r["vector_blob"]))
        for r in rows
    ]
    pairs: list[dict] = []
    n = len(decoded)
    for i in range(n):
        ra, va = decoded[i]
        for j in range(i + 1, n):
            rb, vb = decoded[j]
            if ra["sha256"] == rb["sha256"]:
                continue
            if len(va) != len(vb):
                continue
            sim = cosine_similarity(va, vb)
            if sim >= threshold:
                pairs.append(
                    {
                        "file_a_id": int(ra["id"]),
                        "file_a_path": ra["current_path"],
                        "file_b_id": int(rb["id"]),
                        "file_b_path": rb["current_path"],
                        "similarity": round(sim, 4),
                        "is_suggestion": True,
                        "advisory": "AI SUGGESTION: near-duplicate content — manual review only",
                    }
                )
    pairs.sort(key=lambda p: p["similarity"], reverse=True)
    return pairs[:limit]


def suggest_ai_tags(
    conn: sqlite3.Connection,
    *,
    file_id: int | None = None,
    category: str | None = None,
    categories: Sequence[str] | None = DEFAULT_AI_CATEGORIES,
    include_all_categories: bool = False,
    limit: int = 5,
    model: str = DEFAULT_CHAT_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
) -> dict:
    """Use local LLM (`llama3.2`) to propose advisory tags & PARA placement without mutating files."""
    if file_id is not None:
        row = get_file_by_id(conn, file_id)
        rows = [row] if row else []
    else:
        clauses = [
            "status = 'active'",
            "NOT EXISTS (SELECT 1 FROM ai_suggestions s WHERE s.file_id = files.id)",
        ]
        params: list[object] = []
        if category:
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category)
        elif not include_all_categories and categories:
            placeholders = ", ".join("LOWER(?)" for _ in categories)
            clauses.append(f"LOWER(category) IN ({placeholders})")
            params.extend(categories)
        params.append(limit)
        rows = conn.execute(
            f"SELECT * FROM files WHERE {' AND '.join(clauses)} "
            "ORDER BY EXISTS (SELECT 1 FROM file_content_meta fcm WHERE fcm.file_id = files.id) DESC, id DESC LIMIT ?",
            params,
        ).fetchall()

    fts_cache = _load_fts_preview_cache(conn)
    results: list[dict] = []
    for row in rows:
        fid = int(row["id"])
        text = _get_text_for_file(conn, row, fts_cache=fts_cache)[:2500]
        prompt = (
            "Analyze this local file metadata and snippet. Respond strictly as JSON with keys:\n"
            '{"tags": ["2 to 4 lowercase-hyphenated topic tags"], '
            '"suggested_para": "one of 01_Projects|02_Areas|03_Resources|04_Archives", '
            '"confidence": 0.0_to_1.0}\n\n'
            f"Filename: {row['original_filename']}\n"
            f"Category: {row['category']}\n"
            f"Snippet:\n{text}\n"
        )
        try:
            parsed = generate_json(prompt, model=model, host=host)
        except OllamaUnavailableError as exc:
            return {"available": False, "suggestions": results, "error": str(exc)}

        tags = [str(t).strip().lower().replace(" ", "-") for t in parsed.get("tags", []) if str(t).strip()][:4]
        para = str(parsed.get("suggested_para", "")).strip()
        conf_raw = parsed.get("confidence", 0.7)
        try:
            conf = max(0.0, min(1.0, float(conf_raw)))
        except (TypeError, ValueError):
            conf = 0.7

        created_ids: list[int] = []
        for t in tags:
            created_ids.append(
                upsert_ai_suggestion(
                    conn,
                    file_id=fid,
                    suggestion_type="tag",
                    value=t,
                    confidence=conf,
                    model=model,
                )
            )
        if para in {"01_Projects", "02_Areas", "03_Resources", "04_Archives"}:
            upsert_ai_suggestion(
                conn,
                file_id=fid,
                suggestion_type="para_bucket",
                value=para,
                confidence=conf,
                model=model,
            )

        results.append(
            {
                "file_id": fid,
                "filename": row["original_filename"],
                "tags_suggested": tags,
                "para_suggested": para,
                "confidence": conf,
                "suggestion_ids": created_ids,
                "is_suggestion": True,
            }
        )

    conn.commit()
    return {"available": True, "suggestions": results}


def sync_ai_and_fts_index(
    conn: sqlite3.Connection,
    config: dict | None = None,
    *,
    category: str | None = None,
    all_categories: bool = False,
    limit: int | None = None,
    model: str = DEFAULT_EMBED_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    reconcile_missing: bool = True,
) -> dict:
    """Lifecycle-aware index sync: purge deleted/quarantined rows, update FTS5, and embed eligible files."""
    missing_removed = reconcile_missing_active_files(conn) if reconcile_missing else 0
    inactive_cleanup = cleanup_inactive_indexes(conn)
    conn.commit()

    fts_stats = index_active_files(conn, category=category)
    cats = resolve_ai_categories(
        config, category=category, all_categories=all_categories
    )
    embed_stats = embed_indexed_files(
        conn,
        model=model,
        host=host,
        category=category,
        categories=cats,
        include_all_categories=all_categories,
        limit=limit,
    )
    knn_stats = rebuild_knn_index(conn)
    return {
        "missing_removed": missing_removed,
        "inactive_cleanup": inactive_cleanup,
        "fts": fts_stats,
        "embeddings": embed_stats,
        "knn": knn_stats,
    }


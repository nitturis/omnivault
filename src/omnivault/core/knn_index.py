"""CPU-only HNSW approximate nearest-neighbor index and precomputed SQLite sparse k-NN graph."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Sequence

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

try:
    import hnswlib as _hnswlib  # type: ignore
except ImportError:  # pragma: no cover
    _hnswlib = None

from omnivault.db.repository import decode_vector, list_file_embeddings

DEFAULT_KNN_K = 12
DEFAULT_KNN_MIN_SIM = 0.50

_HNSW_LOCK = threading.Lock()
_HNSW_INDEX_CACHE: dict[tuple[str, str], dict] = {}


def hnsw_available() -> bool:
    """Return True when both CPU hnswlib and numpy are importable."""
    return _hnswlib is not None and _np is not None


def db_path_from_conn(conn: sqlite3.Connection) -> Path | None:
    """Resolve the filesystem Path for the main SQLite database, or None if in-memory."""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        if rows:
            raw = str(rows[0][2] or "").strip()
            if raw and raw != ":memory:":
                return Path(raw)
    except sqlite3.Error:
        pass
    return None


def resolve_hnsw_paths(db_path: Path) -> tuple[Path, Path]:
    """Return sidecar (index_path, metadata_path) next to the SQLite database."""
    return (
        db_path.with_name(f"{db_path.name}.hnsw"),
        db_path.with_name(f"{db_path.name}.hnsw.meta.json"),
    )


def compute_embedding_stamp(conn: sqlite3.Connection) -> tuple[str, int, int]:
    """Return (stamp, active_embedded_count, dominant_dim) for freshness checks."""
    row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(fe.embedded_at), ''), COALESCE(MAX(fe.file_id), 0) "
        "FROM file_embeddings fe "
        "JOIN files f ON f.id = fe.file_id "
        "WHERE f.status = 'active'"
    ).fetchone()
    cnt = int(row[0] or 0) if row else 0
    max_at = str(row[1] or "") if row else ""
    max_fid = int(row[2] or 0) if row else 0
    dim_row = conn.execute(
        "SELECT fe.dims, COUNT(*) AS c "
        "FROM file_embeddings fe "
        "JOIN files f ON f.id = fe.file_id "
        "WHERE f.status = 'active' AND fe.dims > 0 "
        "GROUP BY fe.dims ORDER BY c DESC LIMIT 1"
    ).fetchone()
    dom_dim = int(dim_row[0] or 0) if dim_row else 0
    stamp = f"{cnt}:{max_at}:{max_fid}:{dom_dim}"
    return stamp, cnt, dom_dim


def get_knn_meta(conn: sqlite3.Connection) -> dict[str, str]:
    """Read key-value state from knn_index_meta."""
    try:
        rows = conn.execute("SELECT key, value FROM knn_index_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}
    except sqlite3.Error:
        return {}


def is_knn_edges_fresh(
    conn: sqlite3.Connection,
    *,
    min_sim: float = DEFAULT_KNN_MIN_SIM,
    min_k: int = 6,
) -> bool:
    """Return True if precomputed file_knn_edges match current active embeddings and cover min_sim/min_k."""
    meta = get_knn_meta(conn)
    if not meta:
        return False
    stamp, cnt, _ = compute_embedding_stamp(conn)
    if cnt < 2:
        return meta.get("stamp") == stamp
    if meta.get("stamp") != stamp:
        return False
    try:
        stored_k = int(meta.get("top_k", "0"))
        stored_min_sim = float(meta.get("min_sim", "1.0"))
    except ValueError:
        return False
    return stored_k >= min_k and stored_min_sim <= (min_sim + 1e-6)


def _cosine_pure(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return (dot / denom) if denom > 0.0 else 0.0


def _build_edges_numpy_sparse(
    fids: list[int],
    blobs: list[bytes],
    *,
    top_k: int,
    min_sim: float,
) -> list[tuple[int, int, float]]:
    mat = _np.vstack([_np.frombuffer(b, dtype="<f4") for b in blobs]).astype(
        _np.float32, copy=False
    )
    norms = _np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    n = len(fids)
    k = min(max(int(top_k), 1), n - 1)
    edge_map: dict[tuple[int, int], float] = {}
    block = 512
    for start in range(0, n, block):
        end = min(n, start + block)
        sims = mat[start:end] @ mat.T
        row_len = end - start
        sims[_np.arange(row_len), _np.arange(start, end)] = -2.0
        top_idx = _np.argpartition(sims, -k, axis=1)[:, -k:]
        top_vals = _np.take_along_axis(sims, top_idx, axis=1)
        mask = top_vals >= min_sim
        r_coords, c_coords = _np.nonzero(mask)
        j_indices = top_idx[r_coords, c_coords]
        scores = top_vals[r_coords, c_coords]
        for r_off, j_raw, s_raw in zip(r_coords.tolist(), j_indices.tolist(), scores.tolist()):
            u = fids[start + r_off]
            v = fids[j_raw]
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edge_map or s_raw > edge_map[(a, b)]:
                edge_map[(a, b)] = s_raw
    return [(a, b, round(w, 4)) for (a, b), w in edge_map.items()]


def _build_edges_pure_sparse(
    fids: list[int],
    blobs: list[bytes],
    *,
    top_k: int,
    min_sim: float,
) -> list[tuple[int, int, float]]:
    vecs = [decode_vector(b) for b in blobs]
    n = len(fids)
    edge_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        va = vecs[i]
        cand: list[tuple[float, int]] = []
        for j in range(n):
            if i == j or len(vecs[j]) != len(va):
                continue
            s = _cosine_pure(va, vecs[j])
            if s >= min_sim:
                cand.append((s, j))
        cand.sort(reverse=True)
        for s, j in cand[:top_k]:
            u, v = fids[i], fids[j]
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edge_map or s > edge_map[(a, b)]:
                edge_map[(a, b)] = s
    return [(a, b, round(w, 4)) for (a, b), w in edge_map.items()]


def _save_hnsw_sidecar(
    db_path: Path,
    index,
    *,
    stamp: str,
    dom_dim: int,
    item_count: int,
) -> Path:
    idx_path, meta_path = resolve_hnsw_paths(db_path)
    idx_tmp = idx_path.with_name(f"{idx_path.name}.tmp")
    meta_tmp = meta_path.with_name(f"{meta_path.name}.tmp")
    index.save_index(str(idx_tmp))
    idx_tmp.replace(idx_path)
    meta_payload = {
        "stamp": stamp,
        "dims": dom_dim,
        "count": item_count,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_tmp.write_text(json.dumps(meta_payload), encoding="utf-8")
    meta_tmp.replace(meta_path)
    with _HNSW_LOCK:
        if len(_HNSW_INDEX_CACHE) >= 8:
            _HNSW_INDEX_CACHE.clear()
        _HNSW_INDEX_CACHE[(str(idx_path), stamp)] = {
            "index": index,
            "count": item_count,
            "dims": dom_dim,
        }
    return idx_path


def rebuild_knn_index(
    conn: sqlite3.Connection,
    *,
    top_k: int = DEFAULT_KNN_K,
    min_sim: float = DEFAULT_KNN_MIN_SIM,
    force: bool = False,
) -> dict:
    """Build or refresh CPU HNSW sidecar index and precomputed SQLite file_knn_edges."""
    t0 = time.perf_counter()
    stamp, cnt, dom_dim = compute_embedding_stamp(conn)
    db_path = db_path_from_conn(conn)
    meta = get_knn_meta(conn)

    sidecar_ok = True
    hnsw_path_str = ""
    if hnsw_available() and db_path is not None and cnt >= 2 and dom_dim > 0:
        idx_p, meta_p = resolve_hnsw_paths(db_path)
        hnsw_path_str = str(idx_p)
        if not idx_p.exists() or not meta_p.exists():
            sidecar_ok = False
        else:
            try:
                side_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                sidecar_ok = side_meta.get("stamp") == stamp
            except (OSError, json.JSONDecodeError):
                sidecar_ok = False

    if (
        not force
        and sidecar_ok
        and meta.get("stamp") == stamp
        and int(meta.get("top_k", "0") or 0) >= top_k
        and float(meta.get("min_sim", "1.0") or 1.0) <= (min_sim + 1e-6)
    ):
        return {
            "rebuilt": False,
            "backend": meta.get("backend", "cached"),
            "nodes": cnt,
            "edges": int(meta.get("edge_count", "0") or 0),
            "dims": dom_dim,
            "hnsw_path": hnsw_path_str or None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    rows = list_file_embeddings(conn)
    fids: list[int] = []
    blobs: list[bytes] = []
    if dom_dim > 0:
        for r in rows:
            blob = r["vector_blob"]
            dim = int(r["dims"] or (len(blob) // 4 if blob else 0))
            if dim == dom_dim and blob and len(blob) == dom_dim * 4:
                fids.append(int(r["id"]))
                blobs.append(bytes(blob))

    edges: list[tuple[int, int, float]] = []
    backend = "none"
    saved_hnsw: Path | None = None

    if len(fids) >= 2 and dom_dim > 0:
        if hnsw_available():
            raw_mat = _np.vstack([_np.frombuffer(b, dtype="<f4") for b in blobs]).astype(
                _np.float32, copy=False
            )
            norms = _np.linalg.norm(raw_mat, axis=1)
            nz_indices = _np.where(norms > 0.0)[0]
            if len(nz_indices) >= 2:
                nz_mat = raw_mat[nz_indices]
                nz_fids = _np.asarray([fids[int(i)] for i in nz_indices], dtype=_np.int64)
                index = _hnswlib.Index(space="cosine", dim=dom_dim)
                index.init_index(
                    max_elements=max(len(nz_fids), 16),
                    ef_construction=100,
                    M=16,
                    random_seed=42,
                )
                index.add_items(nz_mat, nz_fids)
                index.set_ef(max(64, top_k * 4))
                if db_path is not None:
                    saved_hnsw = _save_hnsw_sidecar(
                        db_path,
                        index,
                        stamp=stamp,
                        dom_dim=dom_dim,
                        item_count=len(nz_fids),
                    )
                k_q = min(top_k + 1, len(nz_fids))
                labels, dists = index.knn_query(nz_mat, k=k_q)
                edge_map: dict[tuple[int, int], float] = {}
                for row_i, u in enumerate(nz_fids.tolist()):
                    for v_raw, dist in zip(labels[row_i].tolist(), dists[row_i].tolist()):
                        v = int(v_raw)
                        if v == u:
                            continue
                        sim = 1.0 - float(dist)
                        if sim >= min_sim:
                            a, b = (u, v) if u < v else (v, u)
                            if (a, b) not in edge_map or sim > edge_map[(a, b)]:
                                edge_map[(a, b)] = sim
                edges = [(a, b, round(w, 4)) for (a, b), w in edge_map.items()]
                backend = "hnswlib"
        elif _np is not None:
            edges = _build_edges_numpy_sparse(fids, blobs, top_k=top_k, min_sim=min_sim)
            backend = "numpy"
        else:
            edges = _build_edges_pure_sparse(fids, blobs, top_k=top_k, min_sim=min_sim)
            backend = "python"

    conn.execute("DELETE FROM file_knn_edges")
    if edges and dom_dim > 0:
        conn.executemany(
            "INSERT OR IGNORE INTO file_knn_edges(src_file_id, dst_file_id, similarity, dims) "
            "VALUES (?, ?, ?, ?)",
            [(u, v, w, dom_dim) for u, v, w in edges],
        )

    now = datetime.now().isoformat(timespec="seconds")
    meta_updates = [
        ("stamp", stamp),
        ("top_k", str(top_k)),
        ("min_sim", str(min_sim)),
        ("dims", str(dom_dim)),
        ("edge_count", str(len(edges))),
        ("backend", backend),
        ("hnsw_path", str(saved_hnsw) if saved_hnsw else ""),
        ("updated_at", now),
    ]
    conn.executemany(
        "INSERT INTO knn_index_meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        meta_updates,
    )
    conn.commit()
    return {
        "rebuilt": True,
        "backend": backend,
        "nodes": len(fids),
        "edges": len(edges),
        "dims": dom_dim,
        "hnsw_path": str(saved_hnsw) if saved_hnsw else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _load_hnsw_index(conn: sqlite3.Connection) -> dict | None:
    if not hnsw_available():
        return None
    db_path = db_path_from_conn(conn)
    if db_path is None:
        return None

    stamp, cnt, dom_dim = compute_embedding_stamp(conn)
    if cnt < 2 or dom_dim <= 0:
        return None

    idx_path, meta_path = resolve_hnsw_paths(db_path)
    cache_key = (str(idx_path), stamp)
    with _HNSW_LOCK:
        cached = _HNSW_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    need_rebuild = not idx_path.exists() or not meta_path.exists()
    if not need_rebuild:
        try:
            side_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if side_meta.get("stamp") != stamp or int(side_meta.get("dims", 0)) != dom_dim:
                need_rebuild = True
        except (OSError, json.JSONDecodeError):
            need_rebuild = True

    if need_rebuild:
        rebuild_knn_index(conn, force=True)
        with _HNSW_LOCK:
            cached = _HNSW_INDEX_CACHE.get(cache_key)
        if cached is not None:
            return cached
        if not idx_path.exists() or not meta_path.exists():
            return None

    try:
        side_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        item_count = int(side_meta.get("count", 0))
        dims = int(side_meta.get("dims", dom_dim))
        if item_count < 2 or dims <= 0:
            return None
        index = _hnswlib.Index(space="cosine", dim=dims)
        index.load_index(str(idx_path), max_elements=item_count)
        entry = {"index": index, "count": item_count, "dims": dims}
        with _HNSW_LOCK:
            if len(_HNSW_INDEX_CACHE) >= 8:
                _HNSW_INDEX_CACHE.clear()
            _HNSW_INDEX_CACHE[cache_key] = entry
        return entry
    except Exception:
        return None


def query_hnsw(
    conn: sqlite3.Connection,
    query_vec: Sequence[float],
    *,
    top_k: int = 150,
    min_score: float = 0.15,
) -> list[tuple[int, float]] | None:
    """Query cached CPU HNSW index; returns list of (file_id, cosine_sim) or None if unavailable."""
    entry = _load_hnsw_index(conn)
    if entry is None:
        return None
    if len(query_vec) != entry["dims"]:
        return None
    qv = _np.asarray(query_vec, dtype=_np.float32)
    if float(_np.linalg.norm(qv)) == 0.0:
        return []
    k = min(max(int(top_k), 1), int(entry["count"]))
    index = entry["index"]
    index.set_ef(max(64, k * 2))
    labels, dists = index.knn_query(qv.reshape(1, -1), k=k)
    hits: list[tuple[int, float]] = []
    for fid_raw, dist in zip(labels[0].tolist(), dists[0].tolist()):
        sim = 1.0 - float(dist)
        if sim >= min_score:
            hits.append((int(fid_raw), sim))
    hits.sort(key=lambda pair: pair[1], reverse=True)
    return hits


def load_precomputed_knn_edges(
    conn: sqlite3.Connection,
    *,
    node_ids: set[int] | None = None,
    threshold: float = 0.78,
    top_k: int = 6,
) -> list[tuple[int, int, float]] | None:
    """Read precomputed sparse k-NN edges from SQLite if fresh; returns None to trigger live build."""
    if not is_knn_edges_fresh(conn, min_sim=threshold, min_k=top_k):
        return None
    rows = conn.execute(
        "SELECT src_file_id, dst_file_id, similarity "
        "FROM file_knn_edges WHERE similarity >= ? ORDER BY similarity DESC",
        (float(threshold),),
    ).fetchall()
    deg: Counter[int] = Counter()
    edges: list[tuple[int, int, float]] = []
    for r in rows:
        u = int(r["src_file_id"])
        v = int(r["dst_file_id"])
        if node_ids is not None and (u not in node_ids or v not in node_ids):
            continue
        if deg[u] >= top_k or deg[v] >= top_k:
            continue
        deg[u] += 1
        deg[v] += 1
        edges.append((u, v, float(r["similarity"])))
    return edges

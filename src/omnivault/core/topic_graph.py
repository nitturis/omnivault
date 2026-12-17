"""Topic graph & spanning tree clustering over local file embeddings and metadata."""
from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path

from omnivault.core.knn_index import DEFAULT_KNN_MIN_SIM, load_precomputed_knn_edges, rebuild_knn_index
from omnivault.core.semantic import DEFAULT_OLLAMA_HOST, cosine_similarity, semantic_search
from omnivault.db.repository import (
    decode_vector,
    get_tags_for_files,
    list_file_embedding_nodes,
    list_file_embeddings,
    matched_keys_in_texts,
    parse_regex_query,
    parse_search_keys,
    search_files,
    search_fts,
    search_regex,
)

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "your", "file",
    "copy", "final", "new", "draft", "data", "doc", "docs", "pdf", "txt", "csv",
    "json", "yaml", "yml", "xml", "xlsx", "pptx", "docx", "ipynb", "html", "zip",
    "tar", "gz", "png", "jpg", "jpeg", "img", "downloads", "documents", "datavault",
    "01", "02", "03", "04", "projects", "areas", "resources", "archives", "part",
    "untitled", "document", "report", "notes", "version", "v1", "v2", "v3",
}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _tokenize_label_terms(text: str) -> list[str]:
    stem = Path(text).stem if "." in text else text
    raw = re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", stem.lower())
    out: list[str] = []
    for tok in raw:
        # Split camelCase-joined identifiers or keep readable words
        parts = re.findall(r"[a-z]+|[0-9]+", tok)
        for p in (parts if len(parts) > 1 else [tok]):
            if len(p) >= 3 and p not in _STOPWORDS and not p.isdigit():
                out.append(p)
    return out


def _compute_edges_numpy(
    vectors_or_blobs: list,
    *,
    threshold: float,
    top_k: int,
    from_blobs: bool = False,
) -> list[tuple[int, int, float]]:
    import numpy as np  # type: ignore

    n = len(vectors_or_blobs)
    if n < 2:
        return []
    if from_blobs:
        mat = np.vstack([np.frombuffer(b, dtype="<f4") for b in vectors_or_blobs]).astype(
            np.float32, copy=False
        )
    else:
        mat = np.asarray(vectors_or_blobs, dtype=np.float32)

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    k = min(max(int(top_k), 1), n - 1)
    edge_map: dict[tuple[int, int], float] = {}
    block = 512
    for start in range(0, n, block):
        end = min(n, start + block)
        sims = mat[start:end] @ mat.T
        row_len = end - start
        sims[np.arange(row_len), np.arange(start, end)] = -2.0
        top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        top_vals = np.take_along_axis(sims, top_idx, axis=1)
        mask = top_vals >= threshold
        r_coords, c_coords = np.nonzero(mask)
        j_indices = top_idx[r_coords, c_coords]
        scores = top_vals[r_coords, c_coords]
        for r_off, j_raw, s_raw in zip(r_coords.tolist(), j_indices.tolist(), scores.tolist()):
            i = start + r_off
            if i == j_raw:
                continue
            a, b = (i, j_raw) if i < j_raw else (j_raw, i)
            if (a, b) not in edge_map or s_raw > edge_map[(a, b)]:
                edge_map[(a, b)] = s_raw

    edges = [(a, b, round(w, 4)) for (a, b), w in edge_map.items()]
    edges.sort(key=lambda e: e[2], reverse=True)
    return edges


def _compute_edges_pure(
    vectors: list[list[float]],
    *,
    threshold: float,
    top_k: int,
) -> list[tuple[int, int, float]]:
    n = len(vectors)
    if n < 2:
        return []
    edge_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        va = vectors[i]
        cand: list[tuple[float, int]] = []
        for j in range(n):
            if i == j or len(vectors[j]) != len(va):
                continue
            s = cosine_similarity(va, vectors[j])
            if s >= threshold:
                cand.append((s, j))
        cand.sort(reverse=True)
        for s, j in cand[:top_k]:
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in edge_map or s > edge_map[(a, b)]:
                edge_map[(a, b)] = s
    edges = [(a, b, round(w, 4)) for (a, b), w in edge_map.items()]
    edges.sort(key=lambda e: e[2], reverse=True)
    return edges


def _compute_similarity_edges(
    vectors: list[list[float]],
    *,
    threshold: float,
    top_k: int,
) -> list[tuple[int, int, float]]:
    """Find top-K strongest edges >= threshold per node using NumPy when available, else stdlib."""
    if len(vectors) < 2:
        return []
    try:
        return _compute_edges_numpy(vectors, threshold=threshold, top_k=top_k)
    except Exception:
        return _compute_edges_pure(vectors, threshold=threshold, top_k=top_k)


def _compute_similarity_edges_blobs(
    blobs: list[bytes],
    *,
    threshold: float,
    top_k: int,
) -> list[tuple[int, int, float]]:
    """Zero-copy NumPy similarity edges straight from float32 BLOBs with pure-Python fallback."""
    if len(blobs) < 2:
        return []
    try:
        return _compute_edges_numpy(blobs, threshold=threshold, top_k=top_k, from_blobs=True)
    except Exception:
        vectors = [decode_vector(b) for b in blobs]
        return _compute_edges_pure(vectors, threshold=threshold, top_k=top_k)


def _extract_mst_and_tree(
    member_indices: list[int],
    comp_edges: list[tuple[int, int, float]],
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]], int, dict]:
    """Run Kruskal Maximum Spanning Tree inside one component and build nested tree from hub root."""
    local_map = {orig: idx for idx, orig in enumerate(member_indices)}
    m = len(member_indices)
    uf = _UnionFind(m)
    sorted_edges = sorted(comp_edges, key=lambda e: e[2], reverse=True)

    tree_edges: list[tuple[int, int, float]] = []
    extra_edges: list[tuple[int, int, float]] = []
    deg_strength = [0.0] * m
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)

    for u, v, w in sorted_edges:
        lu, lv = local_map[u], local_map[v]
        if uf.union(lu, lv):
            tree_edges.append((u, v, w))
            adj[u].append((v, w))
            adj[v].append((u, w))
            deg_strength[lu] += w
            deg_strength[lv] += w
        else:
            extra_edges.append((u, v, w))

    # Root at the node with highest tree degree-strength (central topic exemplar)
    root_local = max(range(m), key=lambda k: deg_strength[k])
    root_orig = member_indices[root_local]

    visited = {root_orig}
    children_map: dict[int, list[tuple[int, float]]] = defaultdict(list)
    q = deque([root_orig])
    while q:
        cur = q.popleft()
        for nb, w in sorted(adj[cur], key=lambda x: x[1], reverse=True):
            if nb not in visited:
                visited.add(nb)
                children_map[cur].append((nb, w))
                q.append(nb)

    def _build_node(orig_idx: int, edge_weight: float | None) -> dict:
        return {
            "idx": orig_idx,
            "edge_weight": edge_weight,
            "children": [_build_node(ch, w) for ch, w in children_map.get(orig_idx, [])],
        }

    return tree_edges, extra_edges[: max(m * 2, 16)], root_orig, _build_node(root_orig, None)


def _lexical_edges(
    nodes_rows: list,
    embed_idx_set: set[int],
    node_terms: list[list[str]],
    matched_keys_by_idx: dict[int, list[str]],
    *,
    threshold: float,
    top_k: int,
) -> list[tuple[int, int, float]]:
    """Fallback edges for query-matched files lacking embeddings (key overlap + filename/path tokens)."""
    n = len(nodes_rows)
    if n < 2:
        return []
    term_sets = [set(node_terms[i]) for i in range(n)]
    edges: list[tuple[int, int, float]] = []
    lex_thr = max(0.50, threshold - 0.18)

    for i in range(n):
        if i in embed_idx_set:
            continue
        cand: list[tuple[float, int]] = []
        ti = term_sets[i]
        mki = set(matched_keys_by_idx.get(i, []))
        cat_i = str(nodes_rows[i]["category"])
        for j in range(n):
            if i == j:
                continue
            tj = term_sets[j]
            union = ti | tj
            jacc = (len(ti & tj) / len(union)) if union else 0.0
            mkj = set(matched_keys_by_idx.get(j, []))
            km = mki & mkj
            key_score = (len(km) / max(len(mki | mkj), 1)) if (mki or mkj) else 0.0
            cat_bonus = 0.12 if str(nodes_rows[j]["category"]) == cat_i else 0.0
            score = min(0.99, 0.55 * jacc + 0.45 * key_score + cat_bonus)
            if score >= lex_thr:
                cand.append((score, j))
        cand.sort(reverse=True)
        for s, j in cand[:top_k]:
            a, b = (i, j) if i < j else (j, i)
            edges.append((a, b, round(s, 4)))
    return edges


def _assemble_graph_payload(
    *,
    nodes_rows: list,
    all_edges: list[tuple[int, int, float]],
    node_terms: list[list[str]],
    tag_map: dict[int, list[str]],
    threshold: float,
    min_cluster_size: int,
    max_components: int,
    query: str | None = None,
    keys: list[str] | None = None,
    matched_keys_by_fid: dict[int, list[str]] | None = None,
    match_types_by_fid: dict[int, list[str]] | None = None,
) -> dict:
    n = len(nodes_rows)
    if n == 0:
        return {
            "query": query or "",
            "keys": keys or [],
            "total_embedded": 0,
            "clustered_files": 0,
            "singletons_count": 0,
            "component_count": 0,
            "threshold": threshold,
            "components": [],
        }

    uf = _UnionFind(n)
    for u, v, _ in all_edges:
        uf.union(u, v)

    comp_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_members[uf.find(i)].append(i)

    comp_edges_map: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for u, v, w in all_edges:
        comp_edges_map[uf.find(u)].append((u, v, w))

    doc_freq: Counter[str] = Counter()
    for i in range(n):
        for t in set(node_terms[i]):
            doc_freq[t] += 1

    mk_map = matched_keys_by_fid or {}
    mt_map = match_types_by_fid or {}
    total_k = len(keys or [])

    def _node_dict(idx: int) -> dict:
        r = nodes_rows[idx]
        fid = int(r["id"])
        return {
            "id": fid,
            "filename": r["original_filename"],
            "current_path": r["current_path"],
            "category": r["category"],
            "source_label": r["source_label"],
            "size_bytes": int(r["size_bytes"]),
            "tags": list(tag_map.get(fid, [])),
            "matched_keys": list(mk_map.get(fid, [])),
            "total_keys": total_k,
            "match_types": list(mt_map.get(fid, [])),
        }

    def _hydrate_tree(node: dict) -> dict:
        info = _node_dict(node["idx"])
        return {
            **info,
            "edge_weight": round(node["edge_weight"], 3) if node["edge_weight"] is not None else None,
            "children": [_hydrate_tree(ch) for ch in node["children"]],
        }

    raw_components = [
        (root_id, members)
        for root_id, members in comp_members.items()
        if len(members) >= min_cluster_size
    ]
    raw_components.sort(key=lambda pair: len(pair[1]), reverse=True)
    singletons_count = sum(
        len(members) for members in comp_members.values() if len(members) < min_cluster_size
    )
    if len(raw_components) > max_components:
        extra_dropped = raw_components[max_components:]
        singletons_count += sum(len(m) for _, m in extra_dropped)
        raw_components = raw_components[:max_components]

    components_out: list[dict] = []
    clustered_total = 0

    for comp_num, (root_id, members) in enumerate(raw_components, 1):
        clustered_total += len(members)
        edges_here = comp_edges_map.get(root_id, [])
        tree_edges, extra_edges, hub_idx, raw_tree = _extract_mst_and_tree(members, edges_here)

        tf: Counter[str] = Counter()
        cats: Counter[str] = Counter()
        for idx in members:
            cats[str(nodes_rows[idx]["category"])] += 1
            for t in set(node_terms[idx]):
                tf[t] += 1
        scored_terms = sorted(
            tf.keys(),
            key=lambda t: tf[t] * (math.log((n + 1) / (doc_freq[t] + 0.5)) + 0.4),
            reverse=True,
        )
        keywords = scored_terms[:5]
        dominant_cat = cats.most_common(1)[0][0] if cats else "Documents"
        topic_label = " · ".join(keywords[:3]) if keywords else f"{dominant_cat} Cluster #{comp_num}"

        node_objs = [_node_dict(idx) for idx in members]
        idx_to_fid = {idx: int(nodes_rows[idx]["id"]) for idx in members}
        edges_out = [
            {
                "source": idx_to_fid[u],
                "target": idx_to_fid[v],
                "weight": round(w, 3),
                "tree": True,
            }
            for u, v, w in tree_edges
        ] + [
            {
                "source": idx_to_fid[u],
                "target": idx_to_fid[v],
                "weight": round(w, 3),
                "tree": False,
            }
            for u, v, w in extra_edges
        ]

        avg_sim = (
            round(sum(w for _, _, w in tree_edges) / len(tree_edges), 3)
            if tree_edges
            else threshold
        )
        components_out.append(
            {
                "component_id": comp_num,
                "label": topic_label,
                "keywords": keywords,
                "categories": dict(cats.most_common()),
                "size": len(members),
                "avg_similarity": avg_sim,
                "root_file_id": idx_to_fid[hub_idx],
                "nodes": node_objs,
                "edges": edges_out,
                "tree": _hydrate_tree(raw_tree),
            }
        )

    return {
        "query": query or "",
        "keys": keys or [],
        "total_embedded": n,
        "clustered_files": clustered_total,
        "singletons_count": singletons_count,
        "component_count": len(components_out),
        "threshold": threshold,
        "components": components_out,
    }


def _build_query_topic_graph(
    conn: sqlite3.Connection,
    *,
    query: str,
    threshold: float,
    top_k: int,
    min_cluster_size: int,
    category: str | None,
    source_label: str | None,
    tag: str | None,
    max_components: int,
    max_query_files: int,
    ollama_host: str,
    tag_map: dict[int, list[str]],
    precomputed_items: list[dict] | None = None,
    regex: bool = False,
) -> dict:
    """Build Connected Components & Spanning Trees strictly over files matched by `query`."""
    rx_pat, rx_flags = parse_regex_query(query, force_regex=regex)
    keys = [rx_pat] if rx_pat else parse_search_keys(query)
    rows_by_id: dict[int, dict | sqlite3.Row] = {}
    match_types_by_fid: dict[int, list[str]] = defaultdict(list)
    matched_keys_by_fid: dict[int, list[str]] = {}

    if precomputed_items is not None:
        for it in precomputed_items[:max_query_files]:
            fid = int(it["id"])
            rows_by_id[fid] = {
                "id": fid,
                "original_filename": it["filename"],
                "current_path": it["current_path"],
                "category": it["category"],
                "source_label": it.get("source_label"),
                "size_bytes": int(it["size_bytes"]),
            }
            match_types_by_fid[fid] = list(it.get("match_types") or [])
            matched_keys_by_fid[fid] = list(it.get("matched_keys") or [])
        nodes_rows = list(rows_by_id.values())
    elif rx_pat:
        rx_res = search_regex(
            conn,
            rx_pat,
            flags=rx_flags,
            category=category,
            source_label=source_label,
            tag=tag,
            limit=max_query_files,
        )
        for r in rx_res.get("fts_items", []):
            fid = int(r["id"])
            if Path(r["current_path"]).exists():
                rows_by_id[fid] = r
                match_types_by_fid[fid].append("fts")
                matched_keys_by_fid[fid] = list(r.get("_matched_keys") or [rx_pat])
        for r in rx_res.get("meta_items", []):
            fid = int(r["id"])
            if Path(r["current_path"]).exists():
                rows_by_id.setdefault(fid, r)
                if "meta" not in match_types_by_fid[fid]:
                    match_types_by_fid[fid].append("meta")
                matched_keys_by_fid.setdefault(fid, list(r.get("_matched_keys") or [rx_pat]))
        nodes_rows = list(rows_by_id.values())[:max_query_files]
    else:
        def _collect(row, engine: str, snippet_text: str = "", preview_text: str = "") -> None:
            fid = int(row["id"])
            p = Path(row["current_path"])
            if not p.exists():
                return
            if fid not in rows_by_id:
                rows_by_id[fid] = row
            if engine not in match_types_by_fid[fid]:
                match_types_by_fid[fid].append(engine)
            pre_mkeys = row["_matched_keys"] if "_matched_keys" in row.keys() else None
            if pre_mkeys is not None and engine == "fts":
                mkeys = list(pre_mkeys)
            else:
                raw_tags = " ".join(tag_map.get(fid, []))
                mkeys = matched_keys_in_texts(
                    keys,
                    row["original_filename"],
                    row["current_path"],
                    row["category"],
                    row["source_label"],
                    raw_tags,
                    snippet_text,
                    preview_text,
                )
            cur = set(matched_keys_by_fid.get(fid, []))
            for k in mkeys:
                if k not in cur:
                    cur.add(k)
                    matched_keys_by_fid.setdefault(fid, []).append(k)

        for r in search_fts(
            conn,
            query,
            category=category,
            source_label=source_label,
            tag=tag,
            limit=max_query_files,
            include_snippet=False,
        ):
            _collect(r, "fts")
        for r in search_files(conn, query=query, category=category, source_label=source_label, tag=tag, limit=max_query_files):
            _collect(r, "meta")

        sem = semantic_search(
            conn, query, host=ollama_host, category=category, source_label=source_label, tag=tag, limit=min(120, max_query_files)
        )
        sem_ids = [int(it["id"]) for it in sem.get("items", [])]
        if sem_ids:
            ph_sem = ", ".join("?" for _ in sem_ids)
            sem_rows = {
                int(sr["id"]): sr
                for sr in conn.execute(
                    f"SELECT * FROM files WHERE status = 'active' AND id IN ({ph_sem})",
                    sem_ids,
                ).fetchall()
            }
            for it in sem.get("items", []):
                row = sem_rows.get(int(it["id"]))
                if row:
                    _collect(row, "semantic")

        ordered_fids = sorted(
            rows_by_id.keys(),
            key=lambda fid: (len(matched_keys_by_fid.get(fid, [])), len(match_types_by_fid[fid]), fid),
            reverse=True,
        )[:max_query_files]
        nodes_rows = [rows_by_id[fid] for fid in ordered_fids]
    n = len(nodes_rows)
    if n == 0:
        return _assemble_graph_payload(
            nodes_rows=[],
            all_edges=[],
            node_terms=[],
            tag_map=tag_map,
            threshold=threshold,
            min_cluster_size=min_cluster_size,
            max_components=max_components,
            query=query,
            keys=keys,
        )

    # Fetch stored embeddings for matched files (skip python float unpack when blobs match dominant dim)
    ordered_node_fids = [int(r["id"]) for r in nodes_rows]
    ph = ", ".join("?" for _ in ordered_node_fids)
    blob_by_fid: dict[int, bytes] = {}
    dim_by_fid: dict[int, int] = {}
    for er in conn.execute(
        f"SELECT file_id, dims, vector_blob FROM file_embeddings WHERE file_id IN ({ph})",
        ordered_node_fids,
    ):
        blob = er["vector_blob"]
        if blob:
            fid_e = int(er["file_id"])
            blob_by_fid[fid_e] = bytes(blob)
            dim_by_fid[fid_e] = int(er["dims"] or (len(blob) // 4))

    node_terms: list[list[str]] = []
    for r in nodes_rows:
        fid = int(r["id"])
        terms = _tokenize_label_terms(r["original_filename"])
        terms.extend(_tokenize_label_terms(" ".join(tag_map.get(fid, []))))
        node_terms.append(terms)

    # Compute embedding edges among embedded nodes + lexical edges for unembedded matches
    embed_indices = [i for i in range(n) if int(nodes_rows[i]["id"]) in blob_by_fid]
    edge_map: dict[tuple[int, int], float] = {}
    if len(embed_indices) >= 2:
        dim_counts = Counter(dim_by_fid[int(nodes_rows[i]["id"])] for i in embed_indices)
        dom_dim = dim_counts.most_common(1)[0][0]
        dom_indices = [i for i in embed_indices if dim_by_fid[int(nodes_rows[i]["id"])] == dom_dim]
        if len(dom_indices) >= 2:
            sub_blobs = [blob_by_fid[int(nodes_rows[i]["id"])] for i in dom_indices]
            if all(len(b) == dom_dim * 4 for b in sub_blobs):
                sub_edges = _compute_similarity_edges_blobs(sub_blobs, threshold=threshold, top_k=top_k)
            else:
                sub_vecs = [decode_vector(b) for b in sub_blobs]
                sub_edges = _compute_similarity_edges(sub_vecs, threshold=threshold, top_k=top_k)
            for lu, lv, w in sub_edges:
                ou, ov = dom_indices[lu], dom_indices[lv]
                a, b = (ou, ov) if ou < ov else (ov, ou)
                edge_map[(a, b)] = max(edge_map.get((a, b), 0.0), w)

    embed_idx_set = set(embed_indices)
    mk_by_idx = {i: matched_keys_by_fid.get(int(nodes_rows[i]["id"]), []) for i in range(n)}
    for u, v, w in _lexical_edges(
        nodes_rows, embed_idx_set, node_terms, mk_by_idx, threshold=threshold, top_k=top_k
    ):
        edge_map[(u, v)] = max(edge_map.get((u, v), 0.0), w)

    all_edges = [(a, b, w) for (a, b), w in edge_map.items()]
    all_edges.sort(key=lambda e: e[2], reverse=True)

    return _assemble_graph_payload(
        nodes_rows=nodes_rows,
        all_edges=all_edges,
        node_terms=node_terms,
        tag_map=tag_map,
        threshold=threshold,
        min_cluster_size=min_cluster_size,
        max_components=max_components,
        query=query,
        keys=keys,
        matched_keys_by_fid=matched_keys_by_fid,
        match_types_by_fid=match_types_by_fid,
    )


def build_topic_graph(
    conn: sqlite3.Connection,
    *,
    query: str | None = None,
    threshold: float = 0.78,
    top_k: int = 6,
    min_cluster_size: int = 2,
    category: str | None = None,
    source_label: str | None = None,
    tag: str | None = None,
    max_components: int = 60,
    max_query_files: int = 240,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    tag_map: dict[int, list[str]] | None = None,
    precomputed_items: list[dict] | None = None,
    regex: bool = False,
) -> dict:
    """Build Connected Components (Topics) + Maximum Spanning Trees over search results or all embeddings."""
    if tag_map is None:
        tag_map = get_tags_for_files(conn)

    q_clean = (query or "").strip()
    if q_clean:
        return _build_query_topic_graph(
            conn,
            query=q_clean,
            threshold=threshold,
            top_k=top_k,
            min_cluster_size=min_cluster_size,
            category=category,
            source_label=source_label,
            tag=tag,
            max_components=max_components,
            max_query_files=max_query_files,
            ollama_host=ollama_host,
            tag_map=tag_map,
            precomputed_items=precomputed_items,
            regex=regex,
        )

    pre_edges: list[tuple[int, int, float]] | None = None
    if threshold >= DEFAULT_KNN_MIN_SIM and not (category or source_label or tag):
        pre_edges = load_precomputed_knn_edges(conn, threshold=threshold, top_k=top_k)
        if pre_edges is None:
            rebuild_knn_index(conn, top_k=max(12, top_k), min_sim=DEFAULT_KNN_MIN_SIM)
            pre_edges = load_precomputed_knn_edges(conn, threshold=threshold, top_k=top_k)

    if pre_edges is not None:
        light_rows = list_file_embedding_nodes(conn, category=category)
        filtered_light = [
            r for r in light_rows
            if (not source_label or (r["source_label"] or "").lower() == source_label.lower())
            and (not tag or tag.lower() in {t.lower() for t in tag_map.get(int(r["id"]), [])})
        ]
        if not filtered_light:
            return _assemble_graph_payload(
                nodes_rows=[],
                all_edges=[],
                node_terms=[],
                tag_map=tag_map,
                threshold=threshold,
                min_cluster_size=min_cluster_size,
                max_components=max_components,
            )
        dim_counts = Counter(int(r["dims"] or 0) for r in filtered_light if int(r["dims"] or 0) > 0)
        dom_dim = dim_counts.most_common(1)[0][0] if dim_counts else 0
        nodes_rows = [r for r in filtered_light if int(r["dims"] or 0) == dom_dim] if dom_dim else filtered_light
        fid_to_idx = {int(r["id"]): idx for idx, r in enumerate(nodes_rows)}
        all_edges = [
            (fid_to_idx[u], fid_to_idx[v], w)
            for u, v, w in pre_edges
            if u in fid_to_idx and v in fid_to_idx
        ]
        all_edges.sort(key=lambda e: e[2], reverse=True)
    else:
        rows = list_file_embeddings(conn, category=category)
        filtered_rows = [
            r for r in rows
            if (not source_label or (r["source_label"] or "").lower() == source_label.lower())
            and (not tag or tag.lower() in {t.lower() for t in tag_map.get(int(r["id"]), [])})
        ]

        dim_buckets: dict[int, list[tuple[sqlite3.Row, bytes]]] = defaultdict(list)
        for r in filtered_rows:
            blob = r["vector_blob"]
            dim = int(r["dims"] or (len(blob) // 4 if blob else 0))
            if blob and dim > 0 and len(blob) == dim * 4:
                dim_buckets[dim].append((r, bytes(blob)))

        if not dim_buckets:
            return _assemble_graph_payload(
                nodes_rows=[],
                all_edges=[],
                node_terms=[],
                tag_map=tag_map,
                threshold=threshold,
                min_cluster_size=min_cluster_size,
                max_components=max_components,
            )

        dominant_dim = max(dim_buckets, key=lambda d: len(dim_buckets[d]))
        bucket = dim_buckets[dominant_dim]
        nodes_rows = [pair[0] for pair in bucket]
        blobs = [pair[1] for pair in bucket]

        all_edges = _compute_similarity_edges_blobs(blobs, threshold=threshold, top_k=top_k)
    node_terms: list[list[str]] = []
    for r in nodes_rows:
        fid = int(r["id"])
        terms = _tokenize_label_terms(r["original_filename"])
        terms.extend(_tokenize_label_terms(" ".join(tag_map.get(fid, []))))
        node_terms.append(terms)

    return _assemble_graph_payload(
        nodes_rows=nodes_rows,
        all_edges=all_edges,
        node_terms=node_terms,
        tag_map=tag_map,
        threshold=threshold,
        min_cluster_size=min_cluster_size,
        max_components=max_components,
    )


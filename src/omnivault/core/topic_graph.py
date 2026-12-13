"""Topic graph & spanning tree clustering over local file embeddings and metadata."""
from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path

from omnivault.core.semantic import cosine_similarity
from omnivault.db.repository import decode_vector, list_file_embeddings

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
    vectors: list[list[float]],
    *,
    threshold: float,
    top_k: int,
) -> list[tuple[int, int, float]]:
    import numpy as np  # type: ignore

    n = len(vectors)
    if n < 2:
        return []
    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    edge_map: dict[tuple[int, int], float] = {}
    block = 512
    for start in range(0, n, block):
        end = min(n, start + block)
        sims = mat[start:end] @ mat.T  # shape (b, n)
        for row_off in range(end - start):
            i = start + row_off
            row = sims[row_off]
            row[i] = -1.0  # exclude self
            if top_k < n:
                idx = np.argpartition(row, -top_k)[-top_k:]
            else:
                idx = np.arange(n)
            for j in idx:
                j_int = int(j)
                if j_int == i:
                    continue
                s = float(row[j_int])
                if s >= threshold:
                    a, b = (i, j_int) if i < j_int else (j_int, i)
                    if (a, b) not in edge_map or s > edge_map[(a, b)]:
                        edge_map[(a, b)] = s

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
    # Only mix vectors of matching dominant dimension to keep matrix multiply valid
    if len(vectors) < 2:
        return []
    try:
        return _compute_edges_numpy(vectors, threshold=threshold, top_k=top_k)
    except Exception:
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


def build_topic_graph(
    conn: sqlite3.Connection,
    *,
    threshold: float = 0.78,
    top_k: int = 6,
    min_cluster_size: int = 2,
    category: str | None = None,
    source_label: str | None = None,
    max_components: int = 60,
    tag_map: dict[int, list[str]] | None = None,
) -> dict:
    """Build Connected Components (Topics) + Maximum Spanning Trees over embedded files."""
    rows = list_file_embeddings(conn, category=category)
    filtered_rows = [
        r for r in rows
        if (not source_label or (r["source_label"] or "").lower() == source_label.lower())
    ]

    # Preload tags & vector decode
    if tag_map is None:
        tag_map = defaultdict(list)
        for tr in conn.execute("SELECT file_id, tag FROM file_tags"):
            tag_map[int(tr["file_id"])].append(str(tr["tag"]))

    # Group by embedding dimensionality (normally uniform 768 for nomic-embed-text)
    dim_buckets: dict[int, list[tuple[sqlite3.Row, list[float]]]] = defaultdict(list)
    for r in filtered_rows:
        vec = decode_vector(r["vector_blob"])
        if vec:
            dim_buckets[len(vec)].append((r, vec))

    if not dim_buckets:
        return {
            "total_embedded": 0,
            "clustered_files": 0,
            "singletons_count": 0,
            "component_count": 0,
            "threshold": threshold,
            "components": [],
        }

    # Pick dominant dimension bucket (all nomic-embed-text rows match)
    dominant_dim = max(dim_buckets, key=lambda d: len(dim_buckets[d]))
    bucket = dim_buckets[dominant_dim]
    nodes_rows = [pair[0] for pair in bucket]
    vectors = [pair[1] for pair in bucket]
    n = len(nodes_rows)

    all_edges = _compute_similarity_edges(vectors, threshold=threshold, top_k=top_k)

    uf = _UnionFind(n)
    for u, v, _ in all_edges:
        uf.union(u, v)

    comp_members: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp_members[uf.find(i)].append(i)

    comp_edges_map: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for u, v, w in all_edges:
        comp_edges_map[uf.find(u)].append((u, v, w))

    # Global document frequency across node metadata for TF-IDF-like distinctive topic naming
    node_terms: list[list[str]] = []
    doc_freq: Counter[str] = Counter()
    for r in nodes_rows:
        fid = int(r["id"])
        terms = _tokenize_label_terms(r["original_filename"])
        terms.extend(_tokenize_label_terms(" ".join(tag_map.get(fid, []))))
        node_terms.append(terms)
        for t in set(terms):
            doc_freq[t] += 1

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

        # Compute distinctive TF-IDF topic keywords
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
        "total_embedded": n,
        "clustered_files": clustered_total,
        "singletons_count": singletons_count,
        "component_count": len(components_out),
        "threshold": threshold,
        "components": components_out,
    }


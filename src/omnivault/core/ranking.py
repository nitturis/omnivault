"""Hybrid relevance scoring and Reciprocal Rank Fusion (RRF) for unified OmniVault search."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


def compute_relevance_score(
    item: dict,
    *,
    keys: list[str],
    raw_query: str = "",
    fts_rank: int | None = None,
    meta_rank: int | None = None,
    sem_rank: int | None = None,
    regex_rank: int | None = None,
) -> float:
    """Compute a unified relevance score placing exact/multi-key/high-BM25/high-AI matches first."""
    score = 0.0
    mkeys = [str(k).lower() for k in (item.get("matched_keys") or [])]
    norm_keys = [str(k).lower() for k in keys if str(k).strip()]
    total_k = len(norm_keys)

    fname = str(item.get("filename") or "")
    fname_l = fname.lower()
    stem_l = Path(fname).stem.lower()
    path_l = str(item.get("current_path") or "").lower()
    tags_l = " ".join(str(t).lower() for t in (item.get("tags") or []))
    norm_q = " ".join(norm_keys) if norm_keys else raw_query.strip().lower()

    # 1. Query-key coverage & completeness bonus (ensures full k/k matches outrank partial hits)
    if total_k > 0:
        matched_set = set(mkeys)
        cov = sum(1 for k in norm_keys if k in matched_set) / total_k
        score += 5.0 * cov
        if total_k > 1 and cov >= 0.999:
            score += 2.5

        # 2. Field weighting: exact filename/stem > tags > FTS body > deep path
        name_hits = sum(1 for k in norm_keys if k in fname_l)
        tag_hits = sum(1 for k in norm_keys if k in tags_l)
        path_only_hits = sum(
            1 for k in norm_keys if (k in path_l and k not in fname_l and k not in tags_l)
        )
        score += 2.2 * (name_hits / total_k)
        score += 1.2 * (tag_hits / total_k)
        score += 0.35 * (path_only_hits / total_k)

    if norm_q:
        if stem_l == norm_q:
            score += 3.0
        elif norm_q in fname_l:
            score += 2.0
        elif norm_q in tags_l:
            score += 1.0

    # 3. FTS5 BM25 content match strength (SQLite FTS5 bm25 is negative; lower = stronger)
    raw_bm25 = item.get("bm25")
    if raw_bm25 is not None:
        mag = max(0.0, -float(raw_bm25))
        score += 1.8 * (mag / (mag + 3.0))

    # 4. Semantic similarity (meaningful boost >= 0.45 so weak ~0.16 hints don't jump exact hits)
    sim = float(item.get("similarity") or 0.0)
    if sim >= 0.45:
        score += 1.8 * sim
    elif sim > 0.0:
        score += 0.35 * sim

    # 5. Regex field quality bonus (if matched via regex)
    score += float(item.get("regex_score") or 0.0)

    # 6. Cross-engine Reciprocal Rank Fusion (RRF)
    if fts_rank is not None:
        score += 0.85 * (60.0 / (60.0 + fts_rank))
    if meta_rank is not None:
        score += 0.55 * (60.0 / (60.0 + meta_rank))
    if sem_rank is not None and sim >= 0.45:
        score += 0.75 * (60.0 / (60.0 + sem_rank))
    if regex_rank is not None:
        score += 0.90 * (60.0 / (60.0 + regex_rank))

    return round(score, 4)


def rank_search_items(
    items: Iterable[dict],
    *,
    keys: list[str],
    raw_query: str = "",
    fts_ranks: dict[int, int] | None = None,
    meta_ranks: dict[int, int] | None = None,
    sem_ranks: dict[int, int] | None = None,
    regex_ranks: dict[int, int] | None = None,
) -> list[dict]:
    """Attach `relevance_score` to every merged candidate and sort most-relevant-first."""
    fr = fts_ranks or {}
    mr = meta_ranks or {}
    sr = sem_ranks or {}
    rr = regex_ranks or {}

    ranked = list(items)
    for it in ranked:
        fid = int(it["id"])
        it["relevance_score"] = compute_relevance_score(
            it,
            keys=keys,
            raw_query=raw_query,
            fts_rank=fr.get(fid),
            meta_rank=mr.get(fid),
            sem_rank=sr.get(fid),
            regex_rank=rr.get(fid),
        )

    ranked.sort(
        key=lambda x: (
            float(x.get("relevance_score") or 0.0),
            len(x.get("matched_keys") or []),
            float(x.get("mtime") or 0.0),
            int(x["id"]),
        ),
        reverse=True,
    )
    return ranked

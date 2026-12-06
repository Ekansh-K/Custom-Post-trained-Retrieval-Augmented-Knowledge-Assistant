from __future__ import annotations


def rrf_fuse(
    rankings: list[list[tuple[str, float]]],
    k: int,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse ranked lists with Reciprocal Rank Fusion (1-based ranks)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return ordered[:k]

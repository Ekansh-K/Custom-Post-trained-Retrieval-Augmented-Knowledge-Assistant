from __future__ import annotations

from collections.abc import Callable

from posttrain.eval.metrics import title_hit, title_ndcg, title_recall


def eval_retrieval(
    examples: list[dict],
    search_fn: Callable[[str, int], list[tuple[str, float]]],
    ks: tuple[int, ...] = (2, 5, 10),
) -> dict:
    max_k = max(ks)
    rec: dict[int, list[float]] = {k: [] for k in ks}
    hits: dict[int, list[int]] = {k: [] for k in ks}
    ndcg: dict[int, list[float]] = {k: [] for k in ks}
    for ex in examples:
        ranking = search_fn(ex["question"], max_k)
        ids = [doc_id for doc_id, _ in ranking]
        gold = ex.get("gold_titles") or []
        for k in ks:
            rec[k].append(title_recall(ids, gold, k))
            hits[k].append(title_hit(ids, gold, k))
            ndcg[k].append(title_ndcg(ids, gold, k))
    n = max(len(examples), 1)
    out: dict = {}
    for k in ks:
        out[f"recall@{k}"] = sum(rec[k]) / n
        out[f"hit@{k}"] = sum(hits[k]) / n
        out[f"ndcg@{k}"] = sum(ndcg[k]) / n
    return out

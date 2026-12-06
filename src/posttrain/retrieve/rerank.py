from __future__ import annotations

from posttrain.eval.metrics import title_hit, title_ndcg, title_recall
from posttrain.eval.pass_at_k import gold_slice


def oracle_promote(retrieved_ids: list[str], gold_titles: list[str], k: int = 10) -> list[str]:
    """Keep only the candidate pool. Put gold titles that appear in it first, then the rest."""
    gold = list(dict.fromkeys(gold_titles or []))
    pool = list(retrieved_ids)
    have = set(pool)
    promoted = [t for t in gold if t in have]
    rest = [t for t in pool if t not in set(promoted)]
    return (promoted + rest)[:k]


def retrieval_pack(examples: list[dict], retrieved: dict[str, list[str]], k: int = 10) -> dict:
    n = max(len(examples), 1)
    rec = []
    hit = []
    ndcg = []
    slices = {"all": 0, "partial": 0, "zero": 0, "empty": 0}
    for ex in examples:
        ids = retrieved.get(ex["id"]) or []
        gold = ex.get("gold_titles") or []
        rec.append(title_recall(ids, gold, k))
        hit.append(title_hit(ids, gold, k))
        ndcg.append(title_ndcg(ids, gold, k))
        sl = gold_slice(ids, gold, k)
        slices[sl] = slices.get(sl, 0) + 1
    return {
        "k": k,
        "n": len(examples),
        "recall": sum(rec) / n,
        "hit": sum(hit) / n,
        "ndcg": sum(ndcg) / n,
        "both_gold_rate": slices["all"] / n,
        "slices": slices,
    }


def pair_texts(question: str, passages: list[dict]) -> list[list[str]]:
    pairs = []
    for p in passages:
        title = p.get("title") or ""
        text = p.get("text") or ""
        pairs.append([question, f"{title} {text}".strip()])
    return pairs


def order_by_scores(ids: list[str], scores: list[float], k: int) -> list[str]:
    ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in ranked[:k]]

from __future__ import annotations

from collections.abc import Callable


def mine_triples(
    examples: list[dict],
    search_fn: Callable[[str, int], list[tuple[str, float]]],
    get_text: Callable[[str], str | None],
    k: int = 20,
    n_neg: int = 2,
) -> list[dict]:
    """Build (query, gold, hard-neg) triples. Hard neg = retrieved non-gold."""
    rows: list[dict] = []
    for ex in examples:
        golds = list(dict.fromkeys(ex.get("gold_titles") or []))
        if not golds:
            continue
        ranking = search_fn(ex["question"], k)
        gold_set = set(golds)
        negs = [doc_id for doc_id, _ in ranking if doc_id not in gold_set][:n_neg]
        if not negs:
            continue
        for gold_id in golds:
            gold_text = get_text(gold_id)
            if not gold_text:
                continue
            for neg_id in negs:
                neg_text = get_text(neg_id)
                if not neg_text:
                    continue
                rows.append(
                    {
                        "query": ex["question"],
                        "gold_id": gold_id,
                        "gold_text": gold_text,
                        "neg_id": neg_id,
                        "neg_text": neg_text,
                    }
                )
    return rows

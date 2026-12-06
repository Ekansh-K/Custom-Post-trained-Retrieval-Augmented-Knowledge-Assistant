from __future__ import annotations

from posttrain.eval.metrics import exact_match, token_f1, title_recall


def eval_qa(examples: list[dict], predictions: dict[str, str]) -> dict:
    ems: list[int] = []
    f1s: list[float] = []
    for ex in examples:
        pred = predictions.get(ex["id"], "")
        gold = ex.get("answer") or ""
        ems.append(exact_match(pred, gold))
        f1s.append(token_f1(pred, gold))
    n = max(len(examples), 1)
    return {
        "em": sum(ems) / n,
        "f1": sum(f1s) / n,
        "n": len(examples),
    }


def citation_support(
    examples: list[dict],
    retrieved: dict[str, list[str]],
    k: int = 10,
) -> float:
    if not examples:
        return 0.0
    scores = [
        title_recall(retrieved.get(ex["id"], []), ex.get("gold_titles") or [], k)
        for ex in examples
    ]
    return sum(scores) / len(scores)

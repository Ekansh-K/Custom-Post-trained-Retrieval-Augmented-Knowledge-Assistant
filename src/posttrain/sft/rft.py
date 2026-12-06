from __future__ import annotations

from posttrain.eval.metrics import exact_match, token_f1
from posttrain.generate.prompts import format_rag_prompt


def pick_kept_answer(
    samples: list[str],
    gold: str,
    min_f1: float = 0.8,
) -> str | None:
    """Prefer an exact match; else the highest-F1 sample at or above min_f1."""
    for sample in samples:
        if exact_match(sample, gold):
            return sample
    best = None
    best_f = min_f1
    for sample in samples:
        score = token_f1(sample, gold)
        if score >= best_f:
            best_f = score
            best = sample
    return best


def to_rft_row(question: str, passages: list[dict], answer: str, ex_id: str) -> dict:
    return {
        "id": ex_id,
        "messages": [
            {"role": "user", "content": format_rag_prompt(question, passages)},
            {"role": "assistant", "content": answer},
        ],
    }

from __future__ import annotations

from posttrain.eval.pass_at_k import gold_slice
from posttrain.generate.prompts import format_rag_prompt


def to_grpo_row(ex: dict, passages: list[dict], slice_name: str) -> dict:
    return {
        "id": ex["id"],
        "answer": ex["answer"],
        "slice": slice_name,
        "prompt": [{"role": "user", "content": format_rag_prompt(ex["question"], passages)}],
    }


def build_grpo_rows(
    examples: list[dict],
    retrieved: dict[str, list[str]],
    passages_for,
    k: int,
    max_rows: int,
) -> list[dict]:
    rows = []
    for ex in examples:
        if max_rows and len(rows) >= max_rows:
            break
        doc_ids = retrieved.get(ex["id"]) or []
        sl = gold_slice(doc_ids, ex.get("gold_titles") or [], k=k)
        if sl == "zero":
            continue
        rows.append(to_grpo_row(ex, passages_for(doc_ids[:k]), sl))
    return rows

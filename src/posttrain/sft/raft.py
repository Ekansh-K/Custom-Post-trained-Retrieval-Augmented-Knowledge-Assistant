from __future__ import annotations

import hashlib
import random
from pathlib import Path

from posttrain.data.corpus import save_jsonl
from posttrain.sft.dataset import filter_eval_ids, to_rag_context_row


def keep_gold(ex_id: str, p: float) -> bool:
    if p <= 0:
        return False
    if p >= 1:
        return True
    digest = hashlib.md5(ex_id.encode("utf-8")).hexdigest()[:8]
    return (int(digest, 16) % 10000) / 10000.0 < p


def gold_quotes(ex: dict) -> list[tuple[str, str]]:
    by_title = {para["title"]: para for para in ex.get("paragraphs") or []}
    out: list[tuple[str, str]] = []
    for fact in ex.get("supporting_facts") or []:
        para = by_title.get(fact["title"])
        if para is None:
            continue
        sents = para.get("sentences") or []
        idx = int(fact["sent_id"])
        if 0 <= idx < len(sents) and sents[idx].strip():
            out.append((fact["title"], sents[idx].strip()))
    return out


def sample_pack(ex: dict, n_distract: int, p: float, rng: random.Random) -> dict:
    gold_set = set(ex.get("gold_titles") or [])
    gold_paras = [para for para in ex["paragraphs"] if para["title"] in gold_set]
    distract = [para for para in ex["paragraphs"] if para["title"] not in gold_set]
    keep = keep_gold(ex["id"], p)
    chosen_distract = list(distract)
    rng.shuffle(chosen_distract)
    chosen_distract = chosen_distract[:n_distract]
    if keep:
        passages = [_as_passage(p) for p in gold_paras + chosen_distract]
    else:
        passages = [_as_passage(p) for p in chosen_distract]
    rng.shuffle(passages)
    return {
        "id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "passages": passages,
        "keep_gold": keep,
        "quotes": gold_quotes(ex),
    }


def _as_passage(para: dict) -> dict:
    return {"title": para["title"], "text": para.get("text") or ""}


NO_EVIDENCE = "The passages do not contain enough evidence."


def format_cot_answer(quotes: list[tuple[str, str]], answer: str) -> str:
    if quotes:
        bits = []
        for title, sent in quotes:
            bits.append(
                f"The document ##begin_quote## {sent} ##end_quote## from {title}."
            )
        reason = " ".join(bits)
    else:
        reason = "The passages do not contain an explicit supporting sentence."
    return f"##Reason: {reason} ##Answer: {answer}"


def to_raft_row(pack: dict, prompt_fn) -> dict:
    user = prompt_fn(pack["question"], pack["passages"])
    if pack.get("keep_gold"):
        assistant = format_cot_answer(pack["quotes"], pack["answer"])
    else:
        assistant = NO_EVIDENCE
    return {
        "id": pack["id"],
        "keep_gold": pack["keep_gold"],
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def build_raft_jsonl(
    examples: list[dict],
    path: str | Path,
    eval_ids: set[str],
    n_distract: int,
    p: float,
    max_rows: int,
    seed: int,
    prompt_fn,
    include_omit_gold: bool = False,
) -> dict:
    kept = filter_eval_ids(examples, eval_ids)
    rng = random.Random(seed)
    rows = []
    n_keep = 0
    n_omit = 0
    for ex in kept:
        if max_rows and len(rows) >= max_rows:
            break
        pack = sample_pack(ex, n_distract=n_distract, p=p, rng=rng)
        if not pack["passages"]:
            continue
        if not pack["keep_gold"] and not include_omit_gold:
            continue
        row = to_raft_row(pack, prompt_fn)
        rows.append(row)
        n_keep += int(pack["keep_gold"])
        n_omit += int(not pack["keep_gold"])
    save_jsonl(path, rows)
    return {
        "n": len(rows),
        "n_keep_gold": n_keep,
        "n_omit_gold": n_omit,
        "p": p,
        "n_distract": n_distract,
        "include_omit_gold": include_omit_gold,
        "eval_ids_excluded": len(eval_ids),
    }


def build_rag_context_jsonl(
    examples: list[dict],
    path: str | Path,
    eval_ids: set[str],
    n_distract: int,
    max_rows: int,
    seed: int,
) -> dict:
    """Gold + distractors, format_rag_prompt, short answer. No CoT, no omit-gold rows."""
    kept = filter_eval_ids(examples, eval_ids)
    rng = random.Random(seed)
    rows = []
    for ex in kept:
        if max_rows and len(rows) >= max_rows:
            break
        pack = sample_pack(ex, n_distract=n_distract, p=1.0, rng=rng)
        if not pack["passages"] or not pack["keep_gold"]:
            continue
        row = to_rag_context_row(ex, pack["passages"])
        rows.append(row)
    save_jsonl(path, rows)
    return {
        "n": len(rows),
        "n_distract": n_distract,
        "eval_ids_excluded": len(eval_ids),
    }

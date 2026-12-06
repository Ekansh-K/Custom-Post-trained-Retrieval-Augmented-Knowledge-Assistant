from __future__ import annotations

from posttrain.eval.pass_at_k import gold_slice


def passages_from_example(ex: dict) -> dict[str, dict]:
    out = {}
    for para in ex.get("paragraphs") or []:
        title = para.get("title") or ""
        if not title:
            continue
        out[title] = {"title": title, "text": para.get("text") or ""}
    return out


def inject_missing_gold(ex: dict, retrieved_ids: list[str], k: int = 10) -> list[dict]:
    """Prepend gold titles missing from hybrid top-k. Uses Hotpot gold paragraphs."""
    by = passages_from_example(ex)
    gold = list(dict.fromkeys(ex.get("gold_titles") or []))
    top = list(retrieved_ids[:k])
    have = set(top)
    missing = [t for t in gold if t not in have]
    pack: list[dict] = []
    seen: set[str] = set()
    for title in missing + top:
        if title in seen:
            continue
        seen.add(title)
        pack.append(by.get(title) or {"title": title, "text": ""})
    return pack


def oracle_slice(ex: dict, retrieved_ids: list[str], k: int = 10) -> dict:
    sl = gold_slice(retrieved_ids, ex.get("gold_titles") or [], k=k)
    gold = set(ex.get("gold_titles") or [])
    have = set(retrieved_ids[:k]) & gold
    return {
        "slice": sl,
        "n_gold": len(gold),
        "n_hit": len(have),
        "n_injected": max(0, len(gold) - len(have)),
    }

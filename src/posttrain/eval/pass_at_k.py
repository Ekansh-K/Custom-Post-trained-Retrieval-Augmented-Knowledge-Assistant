from __future__ import annotations

from collections import Counter, defaultdict

from posttrain.eval.metrics import exact_match, normalize_answer, token_f1


def gold_slice(retrieved_ids: list[str], gold_titles: list[str], k: int = 10) -> str:
    gold = set(gold_titles)
    if not gold:
        return "empty"
    hit = len(gold & set(retrieved_ids[:k]))
    if hit == 0:
        return "zero"
    if hit >= len(gold):
        return "all"
    return "partial"


def pass_at_g(samples: list[str], gold: str) -> int:
    return int(any(exact_match(s, gold) for s in samples))


def grounded_pick(samples: list[str], passages: list[dict]) -> str:
    """Prefer a sample whose normalized text appears in the retrieved passages."""
    if not samples:
        return ""
    ctx = normalize_answer(
        " ".join((p.get("text") or "") + " " + (p.get("title") or "") for p in passages)
    )
    ctx_toks = set(ctx.split())

    def score(s: str) -> tuple:
        n = normalize_answer(s)
        if not n:
            return (0, 0.0, 0)
        toks = n.split()
        overlap = sum(t in ctx_toks for t in toks) / len(toks)
        contained = 1 if n in ctx else 0
        return (contained, overlap, -len(toks))

    return max(samples, key=score)


def majority_vote(samples: list[str]) -> str:
    """Most common Hotpot-normalized string. Tie: first sample that has that count."""
    if not samples:
        return ""
    counts = Counter(normalize_answer(s) for s in samples)
    best_n = max(counts.values())
    for s in samples:
        if counts[normalize_answer(s)] == best_n:
            return s
    return samples[0]


def choose_prompt_batch(g: int, vram_gb: float) -> int:
    """Concurrent sequences target: ~32 on 24GB L4, ~64 on 44GB L40S."""
    g = max(int(g), 1)
    if vram_gb >= 40:
        budget = 64
    elif vram_gb >= 20:
        budget = 32
    else:
        budget = 8
    return max(1, min(16, budget // g))


def summarize_pass_rows(rows: list[dict], g: int) -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by["overall"].append(row)
        by[row["slice"]].append(row)

    def pack(items: list[dict]) -> dict:
        n = max(len(items), 1)
        greedy = sum(int(r["greedy_em"]) for r in items) / n
        pas = sum(int(r["pass_g"]) for r in items) / n
        mean_hits = sum(int(r["n_correct"]) for r in items) / n
        maj = sum(int(r.get("majority_em") or 0) for r in items) / n
        gnd = sum(int(r.get("grounded_em") or 0) for r in items) / n
        f1s = [float(r["majority_f1"]) for r in items if "majority_f1" in r]
        out = {
            "n": len(items),
            "greedy_em": greedy,
            "pass_at_g": pas,
            "majority_em": maj,
            "majority_delta": maj - greedy,
            "grounded_em": gnd,
            "grounded_delta": gnd - greedy,
            "delta": pas - greedy,
            "mean_correct_in_g": mean_hits,
            "g": g,
        }
        if f1s:
            out["majority_f1"] = sum(f1s) / n
        return out

    return {name: pack(items) for name, items in sorted(by.items())}

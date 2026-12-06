"""QA and retrieval metrics (Hotpot/SQuAD-style normalize)."""

from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def normalize_answer(s: str) -> str:
    """Lower, strip punctuation, strip articles, collapse whitespace."""
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLE_RE.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def title_recall(retrieved_ids: list[str], gold_titles: list[str], k: int) -> float:
    gold = set(gold_titles)
    if not gold:
        return 1.0
    top = set(retrieved_ids[:k])
    return len(gold & top) / len(gold)


def title_hit(retrieved_ids: list[str], gold_titles: list[str], k: int) -> int:
    gold = set(gold_titles)
    if not gold:
        return 1
    top = set(retrieved_ids[:k])
    return int(bool(gold & top))


def title_ndcg(retrieved_ids: list[str], gold_titles: list[str], k: int) -> float:
    gold = set(gold_titles)
    if not gold:
        return 1.0
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in gold:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(k, len(gold))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def paired_disagreement(em_a: list[int], em_b: list[int]) -> dict:
    if len(em_a) != len(em_b):
        raise ValueError("paired lists must match")
    a_only = sum(int(a and not b) for a, b in zip(em_a, em_b))
    b_only = sum(int(b and not a) for a, b in zip(em_a, em_b))
    both = sum(int(a and b) for a, b in zip(em_a, em_b))
    neither = len(em_a) - a_only - b_only - both
    return {
        "n": len(em_a),
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "delta_count": b_only - a_only,
    }


def paired_bootstrap_delta(
    scores_a: list[float],
    scores_b: list[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Mean(b)-mean(a) with percentile CI. scores are per-example 0/1 or F1."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("need non-empty paired scores")
    rng = random.Random(seed)
    n = len(scores_a)
    diffs = [scores_b[i] - scores_a[i] for i in range(n)]
    point = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        acc = 0.0
        for _j in range(n):
            acc += diffs[rng.randrange(n)]
        boots.append(acc / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "delta": point,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "n": n,
        "n_boot": n_boot,
    }

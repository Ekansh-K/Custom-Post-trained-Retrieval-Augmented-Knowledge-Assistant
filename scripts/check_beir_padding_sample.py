"""Check how FP16 reranking affects fresh initial searches on public training questions."""
from collections import Counter
from contextlib import closing
from heapq import nsmallest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.check_answer_review import eligible, training_inputs
from posttrain.data.hotpot_migration import DATASET_REVISION
from posttrain.eval.beir import grouped_scores
from posttrain.retrieve.beir_service import load_beir_service
from posttrain.retrieve.snapshot import digest, write_json


def select(rows, size=512):
    sample = nsmallest(size, rows, key=lambda row: digest(["padding-v1", row["id"]]))
    if len(sample) != size:
        raise ValueError("Insufficient disjoint training questions")
    return sample


def compare_scores(pool, original, grouped, support):
    if len(pool) < 4 or len(set(pool)) != len(pool):
        raise ValueError("Expected distinct reranking candidates")
    scores = np.array([original, grouped], dtype=float)
    if scores.shape != (2, len(pool)) or not np.isfinite(scores).all():
        raise ValueError("Invalid candidate scores")
    ranks = np.argsort(-scores, axis=1, kind="stable")
    top = [[pool[i] for i in rank[:3]] for rank in ranks]
    delta = np.abs(scores[0] - scores[1])
    return {"original": top[0], "grouped": top[1],
            "original_gap": original[ranks[0, 2]] - original[ranks[0, 3]],
            "grouped_gap": grouped[ranks[1, 2]] - grouped[ranks[1, 3]],
            "changed_scores": int(np.count_nonzero(delta)), "max_delta": float(delta.max()),
            "support_hits": [len(set(titles) & support) for titles in top],
            "support_count": len(support)}


def measure(index, row):
    question = row["question"].strip()
    model = index.reranker
    result = {}
    score = model.score

    def record(pairs):
        values, stats = score(pairs)
        result.update(pairs=pairs, scores=values)
        return values, stats

    with patch.object(model, "score", record):
        _, pool, ranked = index.rank_hybrid(question, question, None, initial=True)
    if len(pool) != 20:
        raise ValueError("Expected the default 20 candidates")
    grouped = grouped_scores(model, result["pairs"])
    check = compare_scores(pool, result["scores"], grouped, set(row["supporting_facts"]["title"]))
    if check["original"] != [d["title"] for d in ranked[:3]]:
        raise ValueError("Baseline disagrees with service")
    selected = set(check["original"] + check["grouped"])
    index.verify_evidence([d for d in ranked if d["title"] in selected])
    return {"id": row["id"], "pool_sha256": digest(pool), **check}


def summarize(records):
    changes = [r for r in records if r["original"] != r["grouped"]]
    swaps = [r for r in changes if set(r["original"]) != set(r["grouped"])]
    return {"questions": len(records), "changed_ordered_top3": len(changes),
            "changed_membership": len(swaps),
            "original_gap_at_most_0.1": sum(r["original_gap"] <= 0.1 for r in records),
            "changed_scores": sum(r["changed_scores"] for r in records),
            "max_delta": max(r["max_delta"] for r in records),
            "all_support_titles": [sum(r["support_hits"][i] == r["support_count"] for r in records)
                                   for i in (0, 1)],
            "changed_support_hits": sum(a != b for a, b in (r["support_hits"] for r in records))}


def main():
    paths, excluded, seen = training_inputs()
    counts = Counter()
    sample = select(eligible(paths, excluded, seen, counts, columns=["id", "question", "supporting_facts"]))
    print("Selected", len(sample), "questions", flush=True)
    records = []
    with closing(load_beir_service(ROOT)) as service:
        for row in sample:
            records.append(measure(service.env, row))
            if len(records) % 32 == 0:
                print(len(records), summarize(records), flush=True)
        report = {"scope": "Public training sample for initial retrieval only. No generation or held-out test.",
                  "selection": "Lowest 512 digests of [padding-v1, id] after exclusions and text deduplication.",
                  "dataset_revision": DATASET_REVISION, "excluded_ids_sha256": digest(sorted(excluded)),
                  "sample_sha256": digest(sample), "counts": dict(counts), "service": service.describe(),
                  "support_order": ["original", "grouped"], **summarize(records), "records": records}
    write_json(ROOT / "artifacts/beir_padding_validation.json", report)


if __name__ == "__main__":
    main()

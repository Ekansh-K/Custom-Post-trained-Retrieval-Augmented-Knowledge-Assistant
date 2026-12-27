"""Replay the development searches that triggered a full reranking fallback."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.check_beir_padding_sample import eligible, select, training_inputs
from posttrain.eval.beir import GROUPING_GAP, grouped_scores
from posttrain.retrieve.beir_service import load_beir_service
from posttrain.retrieve.snapshot import digest, write_json


def compare(index, row, reference, selective_first):
    question = row["question"].strip()
    model = index.reranker
    score = model.score
    times, ranks, retries = {}, {}, {}

    def both(pairs):
        original, stats = score(pairs)
        modes = ("selective", "full") if selective_first else ("full", "selective")
        for mode in modes:
            calls = []

            def capture(batch):
                calls.append(batch)
                return score(batch)

            recorder = SimpleNamespace(score=capture, batch_size=model.batch_size)
            start = perf_counter()
            values = grouped_scores(recorder, pairs, fallback_gap=GROUPING_GAP, selective=mode == "selective")
            times[mode] = (perf_counter() - start) * 1000
            if len(calls) != 2 or (mode == "full" and values != original):
                raise ValueError("Cannot reproduce the original fallback")
            retries[mode] = len(calls[1])
            ranks[mode] = sorted(range(len(values)), key=lambda i: -values[i])[:3]
        return original, stats

    with patch.object(model, "score", both):
        _, pool, ranked = index.rank_hybrid(question, question, None, initial=True)
    titles = {key: [pool[i] for i in ranks[key]] for key in ranks}
    if (len(pool) != 20 or digest(pool) != reference["pool_sha256"]
            or [d["title"] for d in ranked[:3]] != reference["original"]
            or titles["full"] != reference["guarded"]):
        raise ValueError(f"Candidate pool or reference changed for {row['id']}")
    selected = set(titles["full"] + titles["selective"])
    index.verify_evidence([d for d in ranked if d["title"] in selected])
    return {"id": row["id"], "pool_sha256": digest(pool), "selective_first": selective_first,
            "original": reference["original"], "raw": reference["raw"], **titles,
            "rescored": retries["selective"], "ms": times}


def summarize(rows):
    result = {"questions": len(rows), "raw_changes": sum(r["raw"] != r["original"] for r in rows),
              "selective_changes": sum(r["selective"] != r["original"] for r in rows),
              "rescored_candidates": sum(r["rescored"] for r in rows),
              "retry_sizes": dict(Counter(r["rescored"] for r in rows)),
              "selective_faster": sum(r["ms"]["selective"] < r["ms"]["full"] for r in rows)}
    for mode in ("full", "selective"):
        times = [r["ms"][mode] for r in rows]
        result[mode] = {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
                        "p95_ms": float(np.percentile(times, 95))}
    return result


def main():
    prior = json.loads((ROOT / "artifacts/beir_padding_guard.json").read_bytes())
    paths, excluded, seen = training_inputs()
    sample = select(eligible(paths, excluded, seen, Counter(), columns=["id", "question", "supporting_facts"]), 768)
    if digest(sample) != prior["sample_sha256"] or prior["gap"] != GROUPING_GAP:
        raise ValueError("Sample or fallback threshold changed")
    rows = []
    with closing(load_beir_service(ROOT)) as service:
        if service.describe() != prior["service"]:
            raise ValueError("Retrieval settings changed")
        for row, ref in zip(sample, prior["records"], strict=True):
            if row["id"] != ref["id"]:
                raise ValueError("Sample order changed")
            if ref["fallback"]:
                rows.append(compare(service.env, row, ref, bool(len(rows) % 2)))
                if len(rows) % 16 == 0:
                    print(len(rows), summarize(rows), flush=True)
    if len(rows) != prior["overall"]["fallbacks"]:
        raise ValueError("Unexpected fallback count")
    report = {"scope": "Initial reranking only on prior fallback questions. Each mode includes grouped scoring and retry.",
              "reference_sha256": digest(prior["records"]), "sample_sha256": digest(sample),
              "gap": GROUPING_GAP, "service": prior["service"], "reserved_final_test_executed": False,
              "overall": summarize(rows), "full_first": summarize(rows[::2]),
              "selective_first": summarize(rows[1::2]), "records": rows}
    write_json(ROOT / "artifacts/beir_padding_selective.json", report)


if __name__ == "__main__":
    main()

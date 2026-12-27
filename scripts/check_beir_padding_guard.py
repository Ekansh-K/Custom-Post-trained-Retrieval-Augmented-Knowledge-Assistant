"""Compare guarded and original reranking on identical full-index candidate pools."""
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

from scripts.check_beir_padding_sample import compare_scores, eligible, select, training_inputs
from posttrain.eval.beir import GROUPING_GAP, grouped_scores, length_order
from posttrain.retrieve.beir_service import load_beir_service
from posttrain.retrieve.snapshot import digest, write_json


def measure(index, row, grouped_first):
    question = row["question"].strip()
    model = index.reranker
    score = model.score
    calls = []
    times = {}
    values = {}

    def capture(pairs):
        result = score(pairs)
        calls.append(result[0])
        return result

    def both(pairs):
        for mode in (("guarded", "original") if grouped_first else ("original", "guarded")):
            start = perf_counter()
            if mode == "original":
                values[mode], stats = score(pairs)
            else:
                values[mode] = grouped_scores(SimpleNamespace(score=capture), pairs, fallback_gap=GROUPING_GAP)
            times[mode] = (perf_counter() - start) * 1000
        raw = [None] * len(pairs)
        for i, value in zip(length_order(pairs), calls[0], strict=True):
            raw[i] = value
        values["raw"] = raw
        return values["original"], stats

    with patch.object(model, "score", both):
        _, pool, ranked = index.rank_hybrid(question, question, None, initial=True)
    if len(pool) != 20 or len(calls) not in (1, 2):
        raise ValueError("Unexpected pool or score count")
    support = set(row["supporting_facts"]["title"])
    raw, guarded = [compare_scores(pool, values["original"], values[key], support) for key in ("raw", "guarded")]
    if guarded["original"] != [p["title"] for p in ranked[:3]]:
        raise ValueError("Baseline differs from service")
    selected = set(guarded["original"] + raw["grouped"] + guarded["grouped"])
    index.verify_evidence([p for p in ranked if p["title"] in selected])
    return {"id": row["id"], "pool_sha256": digest(pool), "original": guarded["original"],
            "raw": raw["grouped"], "guarded": guarded["grouped"], "fallback": len(calls) == 2,
            "grouped_first": grouped_first, "ms": times}


def summarize(rows):
    result = {"questions": len(rows), "fallbacks": sum(r["fallback"] for r in rows),
              "raw_changes": sum(r["raw"] != r["original"] for r in rows),
              "guarded_changes": sum(r["guarded"] != r["original"] for r in rows)}
    for mode in ("original", "guarded"):
        times = [r["ms"][mode] for r in rows]
        result[mode] = {"median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
                        "p95_ms": float(np.percentile(times, 95))}
    return result


def main():
    prior = json.loads((ROOT / "artifacts/beir_padding_validation.json").read_bytes())
    paths, excluded, seen = training_inputs()
    sample = select(eligible(paths, excluded, seen, Counter(), columns=["id", "question", "supporting_facts"]), 768)
    if digest(sample[:512]) != prior["sample_sha256"]:
        raise ValueError("Previous sample changed")
    rows = []
    with closing(load_beir_service(ROOT)) as service:
        if service.describe() != prior["service"]:
            raise ValueError("Retrieval settings changed")
        for i, row in enumerate(sample):
            rows.append(measure(service.env, row, bool(i % 2)))
            if len(rows) % 64 == 0:
                print(len(rows), summarize(rows), flush=True)
        report = {"scope": "Initial FP16 reranking only, alternating order. First 512 prior questions, next 256 new public training questions.",
                  "service": service.describe(), "gap": GROUPING_GAP, "sample_sha256": digest(sample),
                  "prior": summarize(rows[:512]), "new": summarize(rows[512:]),
                  "same_prior_pools": sum(a["pool_sha256"] == b["pool_sha256"] for a, b in zip(rows[:512], prior["records"], strict=True)),
                  "overall": summarize(rows), "records": rows}
    write_json(ROOT / "artifacts/beir_padding_guard.json", report)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure full-corpus BM25, dense, fused and reranked retrieval on the locked dev set."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import DEV_SHA256
from posttrain.eval.beir import development, evaluation_suffix, open_retrieval, support_metrics
from posttrain.retrieve.snapshot import digest, write_json


def evaluate(index, dev, output):
    cfg = index.cfg["evaluation"]
    ef = index.cfg["qdrant"]["hnsw_ef"]
    identity = {"retrieval": index.identity, "dev_sha256": DEV_SHA256, "hnsw_ef": ef,
                "question_normalization": "strip", "schema_version": 1}
    fp = digest(identity)
    folder = output / fp
    queries = np.stack([index.encode(ex["question"].strip()) for ex in dev])
    print(f"Scoring {len(queries)} queries against every dense shard", flush=True)
    positions, scores = index.reference(queries)
    rows = []
    info = index.client.get_collection(index.name)
    for i, example in enumerate(dev):
        path = folder / f"{i:04d}.json"
        q = example["question"].strip()
        reference = [index.titles[j] for j in positions[i]]
        if path.exists():
            row = json.loads(path.read_bytes())
            if (row["id"] != example["id"] or row["question"] != q or row["fingerprint"] != fp
                    or row["reference"] != reference
                    or row["checksum"] != digest({k: v for k, v in row.items() if k != "checksum"})):
                raise ValueError("Saved retrieval row differs from this run")
        else:
            exact, found, exact_time = index.dense(queries[i])
            max_error = float(np.max(abs(scores[i] - np.array(found))))
            if max_error > cfg["score_atol"]:
                raise ValueError(f"Exact Qdrant score differs from the reference by {max_error}")
            ann, _, ann_time = index.dense(queries[i], ef)
            start = time.perf_counter()
            hybrid = index.hybrid(q, q, exact, initial=True)
            elapsed = time.perf_counter() - start
            row = {"id": example["id"], "question": q, "fingerprint": fp, "reference": reference,
                   "exact": exact, "ann": ann, "ann_recall": len(set(ann).intersection(reference))/index.k,
                   "max_rank_score_error": max_error, "exact_seconds": exact_time, "ann_seconds": ann_time,
                   "fusion_and_rerank_seconds": elapsed, **hybrid}
            row["checksum"] = digest(row)
            write_json(path, row)
        rows.append(row)
        print(f"Verified retrieval {i+1} / {len(dev)}", flush=True)
    passages = [p for row in rows for p in row["passages"]]
    index.verify_evidence(passages)
    metrics = {key: support_metrics([r[key] for r in rows], dev)
               for key in ("bm25", "reference", "exact", "ann", "pool")}
    count = index.identity["passages_returned"]
    metrics[f"reranked_exact_top{count}"] = support_metrics([[p["title"] for p in r["passages"]] for r in rows], dev)
    timing = {key: {"median_ms": float(np.median([r[key] for r in rows])*1000),
                    "p95_ms": float(np.percentile([r[key] for r in rows], 95)*1000)}
              for key in ("exact_seconds", "ann_seconds", "fusion_and_rerank_seconds")}
    recall = float(np.mean([r["ann_recall"] for r in rows]))
    report = {"identity": identity, "fingerprint": fp, "query_count": len(rows),
              "scope": "reconstructed development, full BEIR, initial retrieval",
              "reserved_final_test_executed": False, "historical_experiment_reproduced": False,
              "indexed_vectors_at_start": info.indexed_vectors_count,
              "max_exact_rank_score_error": max(r["max_rank_score_error"] for r in rows),
              "exact_score_tolerance": cfg["score_atol"],
              "exact_identical_order_fraction": sum(r["exact"] == r["reference"] for r in rows)/len(rows),
              "ann_mean_recall_at_k": recall, "ann_min_recall_at_k": min(r["ann_recall"] for r in rows),
              "ann_threshold": cfg["min_ann_recall"], "ann_passed": recall >= cfg["min_ann_recall"],
              "support_metrics": metrics, "timing_excluding_encoding": timing,
              "verified_returned_passages": len(passages), "rows_sha256": digest(rows)}
    suffix = evaluation_suffix(index.identity["rerank_candidates"], count)
    write_json(output / f"initial{suffix}.json", {"report": report, "rows": rows})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank-candidates", type=int, choices=(20, 40), default=20)
    parser.add_argument("--passages", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    suffix = evaluation_suffix(args.rerank_candidates, args.passages)
    rows = development(ROOT)
    with open_retrieval(ROOT, rerank_candidates=args.rerank_candidates, passages_returned=args.passages) as retrieval:
        result = evaluate(retrieval, rows, retrieval.root / "development")
    write_json(ROOT / f"artifacts/beir_retrieval_development{suffix}.json", result)
    print(json.dumps(result, indent=2))

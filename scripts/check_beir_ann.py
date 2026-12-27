#!/usr/bin/env python3
"""Measure HNSW recall and reranking against the saved full BEIR exact run."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.eval.beir import development, open_retrieval, support_metrics
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.env_upgrade import rrf_fuse


def compare(index, dev, initial):
    report, rows = initial["report"], initial["rows"]
    if (digest(rows) != report["rows_sha256"] or index.identity != report["identity"]["retrieval"]
            or [q["id"] for q in dev] != [row["id"] for row in rows]):
        raise ValueError("Full BEIR reference changed")
    limit = index.cfg["evaluation"]["min_ann_recall"]
    ef = report["identity"]["hnsw_ef"]
    trials = []
    queries = None
    reranked = {}
    for scale in (1, 2, 4, 8, 16):
        if scale == 1:
            hits = [(row["ann"], row["ann_seconds"]) for row in rows]
        else:
            if queries is None:
                queries = [index.encode(row["question"]) for row in rows]
            hits = [(titles, seconds) for titles, _, seconds in
                    (index.dense(query, ef * scale) for query in queries)]
        recalls, times, pools, top3 = [], [], [], []
        for row, (titles, seconds) in zip(rows, hits, strict=True):
            recalls.append(len(set(titles) & set(row["reference"])) / index.k)
            times.append(seconds * 1000)
            pool = rrf_fuse([row["bm25"], titles], index.order, rrf_k=60, top_n=20)
            pools.append(pool)
            key = digest([row["question"], pool])
            if key not in reranked:
                if pool == row["pool"]:
                    docs = row["passages"]
                else:
                    found = index.hybrid(row["question"], row["question"], titles, initial=True)
                    if found["pool"] != pool:
                        raise ValueError("Recomputed BM25 and saved pool disagree")
                    docs = found["passages"]
                reranked[key] = [p["title"] for p in docs]
            top3.append(reranked[key])
        trial = {"hnsw_ef": ef * scale, "mean_recall_at_60": float(np.mean(recalls)),
                 "min_recall_at_60": min(recalls), "median_ms": float(np.median(times)),
                 "p95_ms": float(np.percentile(times, 95)), "dense": support_metrics([h[0] for h in hits], dev),
                 "fused_top20": support_metrics(pools, dev), "reranked_top3": support_metrics(top3, dev),
                 "identical_top3_fraction": float(np.mean([a == [p["title"] for p in r["passages"]]
                                                           for a, r in zip(top3, rows, strict=True)]))}
        trials.append(trial)
        print(json.dumps(trial), flush=True)
        if trial["mean_recall_at_60"] >= limit:
            break
    return {"scope": "Development sweep only. Production settings unchanged.",
            "reference_sha256": report["rows_sha256"], "queries": len(dev), "threshold": limit,
            "first_passing_ef": next((t["hnsw_ef"] for t in trials if t["mean_recall_at_60"] >= limit), None),
            "trials": trials}


if __name__ == "__main__":
    with open_retrieval(ROOT) as index:
        initial = json.loads((index.root / "development/initial.json").read_bytes())
        write_json(ROOT / "artifacts/beir_ann_check.json", compare(index, development(ROOT), initial))

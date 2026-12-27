#!/usr/bin/env python3
"""Replay full-corpus development retrieval with different reranker candidate pools."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import DEV_SHA256, missing_support
from posttrain.eval.beir import development, load_candidates, support_metrics
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.env_upgrade import rrf_fuse
from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker


def pools(row, order):
    fused = rrf_fuse([row["bm25"], row["exact"]], order, rrf_k=60, top_n=40)
    if fused[:20] != row["pool"]:
        raise ValueError("Saved fusion order differs from replay")
    dense = row["exact"][:20]
    return {"rrf20": fused[:20], "dense20": dense, "rrf40": fused,
            "rrf20_plus_dense20": list(dict.fromkeys(fused[:20] + dense))}


def rank_pools(row, docs, order, model):
    candidates = pools(row, order)
    titles = list(dict.fromkeys(t for pool in candidates.values() for t in pool))
    scores = {}
    # Keep the original 20 in their own batches so FP16 padding matches the baseline.
    for batch in (titles[:20], titles[20:]):
        if batch:
            values, _ = model.score([[row["question"], f"{t} {docs[t]}"] for t in batch])
            scores.update(zip(batch, values, strict=True))
    return {key: sorted(pool, key=scores.__getitem__, reverse=True) for key, pool in candidates.items()}


def summarize(rankings, dev, docs, baseline):
    trials = {}
    for name in rankings[0]:
        ranked = [r[name] for r in rankings]
        trial = {"mean_candidates": sum(map(len, ranked)) / len(ranked),
                 "pool": support_metrics(ranked, dev)}
        for k in (3, 5):
            top = [titles[:k] for titles in ranked]
            complete = {q["id"] for q, titles in zip(dev, top, strict=True)
                        if not missing_support(q, {t: docs[t] for t in titles})}
            trial[f"top{k}"] = {**support_metrics(top, dev), "complete_evidence": len(complete),
                                "gained": len(complete - baseline), "lost": len(baseline - complete)}
        trials[name] = trial
    return trials


def main():
    root = ROOT / "data/indexes/beir_hotpot_v1"
    initial = json.loads((root / "development/initial.json").read_bytes())
    report, rows = initial["report"], initial["rows"]
    dev = development(ROOT)
    if (report != json.loads((ROOT / "artifacts/beir_retrieval_development.json").read_bytes())
            or digest(rows) != report["rows_sha256"] or report["identity"]["dev_sha256"] != DEV_SHA256
            or [(r["id"], r["question"]) for r in rows] != [(q["id"], q["question"].strip()) for q in dev]):
        raise ValueError("Development retrieval reference changed")
    identity = report["identity"]["retrieval"]
    print("Verifying saved dense shards", flush=True)
    docs, order = load_candidates(root, rows, identity)
    model = CrossEncoderReranker(**identity["reranker"], max_length=512)
    if any(model.loading_info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete reranker weights")
    rankings = []
    for i, row in enumerate(rows, 1):
        ranking = rank_pools(row, docs, order, model)
        if ranking["rrf20"][:3] != [p["title"] for p in row["passages"]]:
            raise ValueError(f"Baseline top three changed at question {i}")
        rankings.append(ranking)
        if i % 16 == 0:
            print(f"Scored {i} / {len(rows)}", flush=True)
    baseline = {q["id"] for q, row in zip(dev, rows, strict=True)
                if not missing_support(q, {p["title"]: p["text"] for p in row["passages"]})}
    result = {"scope": "Initial retrieval on the reconstructed development set. No generation or final test.",
              "reference_sha256": report["rows_sha256"], "queries": len(rows),
              "verified_baseline_top3": len(rankings), "unique_candidates": len(docs),
              "trials": summarize(rankings, dev, docs, baseline)}
    write_json(root / "development/pool_rankings.json", {"reference_sha256": report["rows_sha256"],
               "rankings": rankings})
    write_json(ROOT / "artifacts/beir_pool_check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare Qdrant exact and HNSW searches with the same frozen vector reference."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from qdrant_client import QdrantClient
import yaml

from posttrain.retrieve.embedding import BgeEncoder, EmbeddingRecipe
from posttrain.retrieve.qdrant import QdrantIndex, load_artifact
from posttrain.retrieve.snapshot import corpus_digest, digest, file_digest, write_json
from posttrain.rl.env_upgrade import HybridRerankEnvironment


def support_metrics(predictions, dev):
    recall, both = [], []
    for predicted, ex in zip(predictions, dev):
        gold = set(ex["gold_titles"])
        hits = len(set(predicted) & gold)
        recall.append(hits / len(gold))
        both.append(float(gold.issubset(predicted)))
    return {"mean_support_title_recall": float(np.mean(recall)),
            "all_support_titles_found": float(np.mean(both))}


def latency(samples):
    return {"median_ms": float(np.median(samples) * 1000), "p95_ms": float(np.percentile(samples, 95) * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    parser.add_argument("--rerank", action="store_true", help="Also run the pinned cross-encoder on both hybrid pools")
    parser.add_argument("--report", default="artifacts/qdrant_migration_retrieval.json")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    root, source = ROOT / cfg["index_dir"], ROOT / cfg["snapshot_dir"]
    manifest, docs = load_artifact(root)
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    corpus = json.loads((source / "corpus.json").read_text(encoding="utf-8"))
    dev = json.loads((source / "dev.json").read_text(encoding="utf-8"))
    if (corpus_digest(corpus) != manifest["source_corpus_sha256"]
            or digest(dev) != source_manifest["dev_sha256"]):
        raise ValueError("Evaluation inputs differ from the frozen snapshot")
    for path, expected in source_manifest["reserved_file_sha256"].items():
        if file_digest(ROOT / path) != expected:
            raise ValueError("A reserved split file has changed")
    vectors = np.load(root / "vectors.npy", allow_pickle=False)
    query_key = digest([manifest["index_fingerprint"], source_manifest["dev_sha256"]])
    query_path = root / f"queries_{query_key[:16]}.npy"
    query_meta_path = query_path.with_suffix(".json")
    if query_path.exists() and query_meta_path.exists():
        query_meta = json.loads(query_meta_path.read_text(encoding="utf-8"))
        if query_meta["sha256"] != file_digest(query_path) or query_meta["identity"] != query_key:
            raise ValueError("Query vector checksum mismatch")
        queries = np.load(query_path, allow_pickle=False)
    else:
        encoder = BgeEncoder(EmbeddingRecipe(**manifest["embedding_recipe"]), device=cfg["embedding"]["device"], batch_size=1)
        t = time.perf_counter()
        # Encode one query at a time, matching the online callback's numerical path.
        queries = encoder.encode([e["question"] for e in dev], queries=True)
        query_meta = {"identity": query_key, "count": len(queries), "seconds": time.perf_counter() - t}
        np.save(query_path, queries, allow_pickle=False)
        query_meta["sha256"] = file_digest(query_path)
        write_json(query_meta_path, query_meta)
        del encoder
        import torch
        torch.cuda.empty_cache()
    if queries.shape != (len(dev), manifest["dimension"]):
        raise ValueError("Query vector shape mismatch")

    client = QdrantClient(url=cfg["qdrant"]["url"], timeout=60)
    try:
        index = QdrantIndex(client, manifest["collection"], manifest, docs)
        info = index.check_collection()
        print(json.dumps({"stage": "benchmark", "queries": len(dev), "indexed_vectors": info.indexed_vectors_count}), flush=True)
        k = min(cfg["evaluation"]["top_k"], len(docs))
        atol = cfg["evaluation"]["score_atol"]
        titles, order = [d["title"] for d in docs], {d["title"]: i for i, d in enumerate(docs)}
        predictions = {name: [] for name in ("reference", "exact", "ann")}
        times = {name: [] for name in predictions}
        exact_valid, rank_agreement, recalls, max_errors, tie_differences = [], [], [], [], []
        index.search_vector(queries[0], k, exact=True)
        index.search_vector(queries[0], k, hnsw_ef=cfg["qdrant"]["hnsw_ef"])
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            for ex, q in zip(dev, queries):
                start = time.perf_counter()
                scores = vectors @ q
                positions = np.argsort(-scores, kind="stable")[:k]
                times["reference"].append(time.perf_counter() - start)
                reference = [titles[i] for i in positions]
                predictions["reference"].append(reference)
                for name, exact in (("exact", True), ("ann", False)):
                    start = time.perf_counter()
                    hits = index.search_vector(q, k, exact=exact, hnsw_ef=cfg["qdrant"]["hnsw_ef"])
                    times[name].append(time.perf_counter() - start)
                    predictions[name].append([t for t, _ in hits])
                    if exact:
                        errors = [abs(s - float(scores[order[t]])) for t, s in hits]
                        max_errors.append(max(errors))
                        rank_score_delta = max(abs(float(scores[i]) - float(scores[order[t]]))
                                               for i, (t, _) in zip(positions, hits))
                        exact_valid.append(max(errors) <= atol and rank_score_delta <= atol)
                        if reference != [t for t, _ in hits]:
                            tie_differences.append({"query_id": ex["id"], "max_ranked_score_delta": rank_score_delta,
                                                    "within_score_tolerance": rank_score_delta <= atol})
                rank_agreement.append(float(reference == predictions["exact"][-1]))
                recalls.append(len(set(reference) & set(predictions["ann"][-1])) / k)

        # Source lookup is checked against every document returned by either server search.
        returned = sorted({t for name in ("exact", "ann") for p in predictions[name] for t in p})
        for start in range(0, len(returned), 256):
            index.fetch(returned[start:start + 256])

        cropped = {d["title"]: d for d in docs}
        env = HybridRerankEnvironment(corpus, cropped, pool_k=20, bm25_pool_k=60, dense_pool_k=60, rrf_k=60)
        pools = {"reference": [], "ann": []}
        for row, ex in enumerate(dev):
            for name in pools:
                env.hybrid_cache.clear()
                env.dense_search_fn = lambda query, n, _name=name, _row=row: predictions[_name][_row][:n]
                pools[name].append(env.hybrid_pool(ex["question"]))
        metrics = {name: support_metrics(pred, dev) for name, pred in predictions.items()}
        metrics.update({f"hybrid_{name}_top20": support_metrics(pred, dev) for name, pred in pools.items()})
        rerank_meta = {"executed": False}
        if args.rerank:
            from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker
            reranker = CrossEncoderReranker(cfg["reranker"]["model_id"], cfg["reranker"]["revision"],
                device=cfg["embedding"]["device"], batch_size=cfg["reranker"]["batch_size"], max_length=512)
            rerank_started = time.perf_counter()
            cache, reranked = {}, {"reference": [], "ann": []}
            for row, ex in enumerate(dev):
                for name in reranked:
                    pool = pools[name][row]
                    key = digest([ex["question"], pool])
                    if key not in cache:
                        pairs = [[ex["question"], f"{cropped[t]['title']} {cropped[t]['text']}"] for t in pool]
                        scores, _ = reranker.score(pairs)
                        cache[key] = [pool[i] for i in sorted(range(len(pool)), key=lambda i: (-scores[i], i))[:3]]
                    reranked[name].append(cache[key])
            metrics.update({f"reranked_{name}_top3": support_metrics(pred, dev) for name, pred in reranked.items()})
            rerank_meta = {"executed": True, "seconds": time.perf_counter() - rerank_started,
                           "unique_pools_scored": len(cache), "model": cfg["reranker"],
                           "identical_top3_fraction": float(np.mean([a == b for a, b in zip(reranked["reference"], reranked["ann"])]))}
        report = {
            "baseline_kind": source_manifest["baseline_kind"], "historical_baseline_reproduced": False,
            "index_fingerprint": manifest["index_fingerprint"], "corpus_sha256": source_manifest["corpus_sha256"],
            "dev_ids_sha256": source_manifest["dev_ids_sha256"], "corpus_count": len(docs), "query_count": len(dev),
            "top_k": k, "qdrant_version": client.info().version,
            "python_packages": {p: importlib.metadata.version(p) for p in ("qdrant-client", "torch", "transformers", "numpy", "bm25s")},
            "embedding_recipe": manifest["embedding_recipe"], "query_encoding": query_meta,
            "collection": manifest["collection"], "indexed_vectors_count": info.indexed_vectors_count,
            "hnsw_ef": cfg["qdrant"]["hnsw_ef"], "exact_score_atol": atol,
            "exact_all_queries_pass": all(exact_valid), "exact_identical_order_fraction": float(np.mean(rank_agreement)),
            "exact_max_score_error": max(max_errors), "ann_mean_recall_at_k": float(np.mean(recalls)),
            "exact_order_differences": tie_differences,
            "ann_min_query_recall_at_k": min(recalls), "support_metrics": metrics, "reranker": rerank_meta,
            "warm_latency_excluding_encoding": {name: latency(t) for name, t in times.items()},
            "source_lookup_verified_titles": len(returned), "reserved_split_hashes_unchanged": True,
            "generation_evaluation_executed": False,
            "limitations": ["New reconstructed training-split development snapshot; historical answer scores are not comparable.",
                "Reference uses FP32 dot products over the same FP16-rounded exports. It does not reproduce GPU FP16 matmul bit for bit.",
                "Latency compares local NumPy with serial HTTP Qdrant requests, excludes encoding and reranking, and includes source checks.",
                "Qdrant can use exact scans on small segments even when exact=false; indexed count is reported.",
                "Qwen3.5-9B weights, adapters, and the original two-GPU environment were not restored."],
        }
        write_json(ROOT / args.report, report)
        write_json(root / "evaluation_rows.json", {"dev_ids": [e["id"] for e in dev],
                   "predictions": predictions, "hybrid_pools": pools, "ann_recall": recalls})
        print(json.dumps({k: report[k] for k in ("exact_all_queries_pass", "exact_identical_order_fraction",
                         "exact_max_score_error", "ann_mean_recall_at_k", "support_metrics")}, indent=2))
        if not report["exact_all_queries_pass"] or report["ann_mean_recall_at_k"] < cfg["evaluation"]["min_ann_recall"]:
            raise SystemExit("Retrieval acceptance checks failed; inspect the saved report")
    finally:
        client.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 2 retrieval table: BM25, frozen dense, s2 dense, both hybrids."""

from __future__ import annotations

import argparse
import json

from sentence_transformers import SentenceTransformer

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.eval.report import write_report
from posttrain.eval.retrieval import eval_retrieval
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_bm25, search_dense, search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--embedder-config", default="configs/embedder.yaml")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--report", default="artifacts/s2_report.md")
    args = parser.parse_args()

    domain = load_config(args.config)
    cfg = load_config(args.embedder_config)
    k = int(domain["retrieval"]["k"])
    rrf_k = int(domain["retrieval"]["rrf_k"])
    ks = (2, 5, 10)
    examples = load_jsonl(args.eval_examples)

    frozen = IndexBundle.load(cfg["index_frozen"])
    trained = IndexBundle.load(cfg["index_out"])
    emb_f = SentenceTransformer(cfg["base_id"])
    emb_t = SentenceTransformer(cfg["output_dir"])

    rows_spec = [
        ("bm25", lambda q, kk: search_bm25(frozen, q, kk)),
        ("dense_frozen", lambda q, kk: search_dense(frozen, q, emb_f, kk)),
        ("dense_s2", lambda q, kk: search_dense(trained, q, emb_t, kk)),
        ("hybrid_frozen", lambda q, kk: search_hybrid(frozen, q, emb_f, kk, rrf_k=rrf_k)),
        ("hybrid_s2", lambda q, kk: search_hybrid(trained, q, emb_t, kk, rrf_k=rrf_k)),
    ]
    rows = []
    for name, fn in rows_spec:
        print(f"eval {name}", flush=True)
        metrics = eval_retrieval(examples, fn, ks=ks)
        row = {"retriever": name, "n": len(examples), **metrics}
        print(
            f"{name} recall@10={metrics['recall@10']:.4f} ndcg@10={metrics['ndcg@10']:.4f}",
            flush=True,
        )
        rows.append(row)

    write_report(args.report, rows)
    by = {r["retriever"]: r for r in rows}
    frozen_r = by["dense_frozen"]["recall@10"]
    s2_r = by["dense_s2"]["recall@10"]
    print(json.dumps(rows, indent=2))
    if s2_r > frozen_r:
        print(f"GATE PASS dense_s2 {s2_r:.4f} > frozen {frozen_r:.4f}")
    else:
        print(f"GATE FAIL dense_s2 {s2_r:.4f} <= frozen {frozen_r:.4f}")


if __name__ == "__main__":
    main()

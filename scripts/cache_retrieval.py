#!/usr/bin/env python3
"""Cache BM25 / dense / hybrid top-k ids. Freeze the candidate pools."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.rerank import retrieval_pack
from posttrain.retrieve.search import search_bm25, search_dense, search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--eval-examples", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--retrievers", default="bm25,dense,hybrid")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    examples = load_jsonl(args.eval_examples)
    wanted = [x.strip() for x in args.retrievers.split(",") if x.strip()]

    from sentence_transformers import SentenceTransformer

    bundle = IndexBundle.load(args.index_dir)
    embedder = None
    if "dense" in wanted or "hybrid" in wanted:
        embedder = SentenceTransformer(cfg["retrieval"]["embedder"])

    retrieved: dict[str, dict[str, list[str]]] = {}
    metrics = {}
    t0 = time.time()
    for name in wanted:
        ids_by: dict[str, list[str]] = {}
        t = time.time()
        for ex in examples:
            q = ex["question"]
            if name == "bm25":
                ranking = search_bm25(bundle, q, args.k)
            elif name == "dense":
                ranking = search_dense(bundle, q, embedder, args.k)
            else:
                ranking = search_hybrid(bundle, q, embedder, args.k, rrf_k=rrf_k)
            ids_by[ex["id"]] = [doc_id for doc_id, _ in ranking]
        retrieved[name] = ids_by
        metrics[name] = {
            "k10": retrieval_pack(examples, ids_by, k=10),
            "k5": retrieval_pack(examples, ids_by, k=5),
            "k100": retrieval_pack(examples, ids_by, k=min(args.k, 100)),
            "sec": time.time() - t,
        }
        print(json.dumps({"retriever": name, **metrics[name]["k10"], "k100_recall": metrics[name]["k100"]["recall"]}), flush=True)

    payload = {
        "k": args.k,
        "eval_examples": args.eval_examples,
        "retrievers": wanted,
        "n": len(examples),
        "metrics": metrics,
        "retrieved": retrieved,
        "sec": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"out": args.out, "n": len(examples), "sec": payload["sec"]}))


if __name__ == "__main__":
    main()

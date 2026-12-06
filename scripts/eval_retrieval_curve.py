#!/usr/bin/env python3
"""Frozen hybrid Recall@k curve. Decide rerank only if R@100 >> R@10."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.eval.metrics import title_hit, title_recall
from posttrain.eval.pass_at_k import gold_slice
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--out", default="artifacts/retrieval_curve_dev.json")
    parser.add_argument("--ks", default="10,20,50,100")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    max_k = max(ks)
    examples = load_jsonl(args.eval_examples)

    from sentence_transformers import SentenceTransformer

    bundle = IndexBundle.load(args.index_dir)
    embedder = SentenceTransformer(cfg["retrieval"]["embedder"])

    rec = {k: [] for k in ks}
    hit = {k: [] for k in ks}
    slices = Counter()
    for ex in examples:
        ranking = search_hybrid(bundle, ex["question"], embedder, max_k, rrf_k=rrf_k)
        ids = [doc_id for doc_id, _ in ranking]
        gold = ex.get("gold_titles") or []
        slices[gold_slice(ids, gold, k=10)] += 1
        for k in ks:
            rec[k].append(title_recall(ids, gold, k))
            hit[k].append(title_hit(ids, gold, k))

    n = max(len(examples), 1)
    out = {
        "n": len(examples),
        "slice_at_10": dict(slices),
        "metrics": {
            str(k): {
                "recall": sum(rec[k]) / n,
                "hit": sum(hit[k]) / n,
            }
            for k in ks
        },
    }
    r10 = out["metrics"]["10"]["recall"] if "10" in out["metrics"] else None
    r100 = out["metrics"].get("100", {}).get("recall")
    out["rerank_gap"] = None if r10 is None or r100 is None else r100 - r10
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

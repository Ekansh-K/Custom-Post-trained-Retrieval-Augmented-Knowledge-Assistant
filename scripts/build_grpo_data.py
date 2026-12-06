#!/usr/bin/env python3
"""Hybrid-retrieve Hotpot train (eval ids out, zero-gold out) into GRPO jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.corpus import save_jsonl
from posttrain.data.docstore import JsonlDocStore
from posttrain.data.hotpot import parse_example
from posttrain.rl.dataset import build_grpo_rows
from posttrain.sft.dataset import filter_eval_ids
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--grpo-config", default="configs/grpo.yaml")
    parser.add_argument("--eval-ids", default="data/eval/eval_ids.json")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--out", default="data/s4/hotpot_grpo.jsonl")
    args = parser.parse_args()

    domain = load_config(args.config)
    grpo = load_config(args.grpo_config)
    k = int(domain["retrieval"]["k"])
    raw = load_dataset(domain["dataset"]["hf_id"], domain["dataset"]["config"], split="train")
    examples = filter_eval_ids([parse_example(row) for row in raw], set(json.loads(Path(args.eval_ids).read_text())))
    bundle = IndexBundle.load(args.index_dir)
    store = JsonlDocStore.build(args.corpus)
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(domain["retrieval"]["embedder"])
    retrieved = {}
    for ex in examples[: int(grpo["max_rows"]) * 2]:
        ranking = search_hybrid(bundle, ex["question"], embedder, k, rrf_k=int(domain["retrieval"]["rrf_k"]))
        retrieved[ex["id"]] = [doc_id for doc_id, _ in ranking]

    def passages_for(doc_ids):
        out = []
        for doc_id in doc_ids:
            row = store.get(doc_id)
            out.append({"title": (row or {}).get("title") or doc_id, "text": (row or {}).get("text") or ""})
        return out

    rows = build_grpo_rows(examples, retrieved, passages_for, k=k, max_rows=int(grpo["max_rows"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.out, rows)
    meta = {
        "n": len(rows),
        "n_all": sum(r["slice"] == "all" for r in rows),
        "n_partial": sum(r["slice"] == "partial" for r in rows),
        "max_rows": grpo["max_rows"],
    }
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out, **meta}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mine (query, gold, hard-neg) triples from the frozen dense index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from posttrain.config import load_config
from posttrain.data.corpus import save_jsonl
from posttrain.data.docstore import JsonlDocStore
from posttrain.data.hotpot import parse_example
from posttrain.retrieve.hardneg import mine_triples
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_dense_many


def _passage_text(store: JsonlDocStore, doc_id: str) -> str | None:
    row = store.get(doc_id)
    if row is None:
        return None
    title = row.get("title") or doc_id
    text = row.get("text") or ""
    blob = f"{title} {text}".strip()
    return blob or None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--embedder-config", default="configs/embedder.yaml")
    parser.add_argument("--eval-ids", default="data/eval/eval_ids.json")
    parser.add_argument("--out", default="data/s2/hardneg.jsonl")
    args = parser.parse_args()

    domain = load_config(args.config)
    cfg = load_config(args.embedder_config)
    eval_ids = set(json.loads(Path(args.eval_ids).read_text(encoding="utf-8")))
    raw = load_dataset(domain["dataset"]["hf_id"], domain["dataset"]["config"], split="train")
    examples = []
    for row in raw:
        ex = parse_example(row)
        if ex["id"] in eval_ids:
            continue
        examples.append(ex)
        if len(examples) >= int(cfg["n_mine"]):
            break

    bundle = IndexBundle.load(cfg["index_frozen"])
    store = JsonlDocStore.build(cfg["corpus"])
    embedder = SentenceTransformer(cfg["base_id"])
    k = int(cfg["retrieve_k"])
    n_neg = int(cfg["n_neg"])

    def get_text(doc_id: str):
        return _passage_text(store, doc_id)

    print(f"mining n_questions={len(examples)} k={k} n_neg={n_neg}", flush=True)
    queries = [ex["question"] for ex in examples]
    rankings = search_dense_many(bundle, queries, embedder, k, batch_size=16)
    by_q = {q: rank for q, rank in zip(queries, rankings)}

    def search_fn(query: str, kk: int):
        return by_q[query][:kk]

    triples = mine_triples(examples, search_fn, get_text, k=k, n_neg=n_neg)
    save_jsonl(args.out, triples)
    meta = Path(args.out).with_suffix(".meta.json")
    meta.write_text(
        json.dumps({"n_questions": len(examples), "n_triples": len(triples)}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"n_questions": len(examples), "n_triples": len(triples), "out": args.out}))
    store.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""S1/S4 on hybrid packs with missing gold titles injected. Upper bound for search."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

try:
    import unsloth  # noqa: F401
except Exception:
    pass

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.data.docstore import JsonlDocStore
from posttrain.eval.oracle import inject_missing_gold, oracle_slice
from posttrain.eval.preds import dump_preds
from posttrain.eval.protocol import MAX_NEW_TOKENS
from posttrain.eval.qa import eval_qa
from posttrain.generate.prompts import format_rag_prompt
from posttrain.generate.run import generate_answer, load_generator
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--retrieval", default="artifacts/s0_retrieval.json")
    parser.add_argument("--out", default="artifacts/oracle_gold_s1.json")
    parser.add_argument("--preds-out", default="artifacts/oracle_gold_s1_preds.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    cfg = load_config(args.config)
    k = int(cfg["retrieval"]["k"])
    examples = load_jsonl(args.eval_examples)
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]

    retrieved: dict[str, list[str]] = {}
    ret_path = Path(args.retrieval)
    if ret_path.exists():
        blob = json.loads(ret_path.read_text(encoding="utf-8"))
        retrieved = (blob.get("retrieved") or {}).get("hybrid") or {}
    if len(retrieved) < len(examples):
        from sentence_transformers import SentenceTransformer

        bundle = IndexBundle.load(args.index_dir)
        embedder = SentenceTransformer(cfg["retrieval"]["embedder"])
        for ex in examples:
            if ex["id"] in retrieved:
                continue
            ranking = search_hybrid(
                bundle, ex["question"], embedder, k, rrf_k=int(cfg["retrieval"]["rrf_k"])
            )
            retrieved[ex["id"]] = [doc_id for doc_id, _ in ranking]

    store = None
    store_path = Path(args.corpus)
    if store_path.exists():
        store = JsonlDocStore.build(str(store_path))

    def passages_for(doc_ids: list[str], ex: dict) -> list[dict]:
        by = {p["title"]: p for p in (ex.get("paragraphs") or [])}
        out = []
        for doc_id in doc_ids:
            if doc_id in by:
                out.append({"title": doc_id, "text": by[doc_id].get("text") or ""})
                continue
            if store is not None:
                row = store.get(doc_id)
                if row:
                    out.append({"title": row.get("title") or doc_id, "text": row.get("text") or ""})
                    continue
            out.append({"title": doc_id, "text": ""})
        return out

    print(f"loading generator adapter={args.adapter}", flush=True)
    model, tokenizer = load_generator(model_id, adapter=args.adapter)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x  # noqa: E731

    base_preds = {}
    oracle_preds = {}
    slices = {"all": 0, "partial": 0, "zero": 0, "empty": 0}
    n_injected = 0
    t0 = time.time()
    for ex in tqdm(examples, desc="oracle"):
        ids = retrieved.get(ex["id"]) or []
        info = oracle_slice(ex, ids, k=k)
        slices[info["slice"]] = slices.get(info["slice"], 0) + 1
        n_injected += info["n_injected"]
        base_pack = passages_for(ids[:k], ex)
        oracle_pack = inject_missing_gold(ex, ids, k=k)
        base_preds[ex["id"]] = generate_answer(
            model, tokenizer, format_rag_prompt(ex["question"], base_pack), max_new_tokens=args.max_new_tokens
        )
        oracle_preds[ex["id"]] = generate_answer(
            model, tokenizer, format_rag_prompt(ex["question"], oracle_pack), max_new_tokens=args.max_new_tokens
        )

    base_qa = eval_qa(examples, base_preds)
    ora_qa = eval_qa(examples, oracle_preds)
    payload = {
        "adapter": args.adapter,
        "n": len(examples),
        "slices_at_10": slices,
        "mean_injected": n_injected / max(len(examples), 1),
        "hybrid_em": base_qa["em"],
        "hybrid_f1": base_qa["f1"],
        "oracle_em": ora_qa["em"],
        "oracle_f1": ora_qa["f1"],
        "em_delta": ora_qa["em"] - base_qa["em"],
        "sec": time.time() - t0,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dump_preds(args.preds_out, examples, oracle_preds, extra={"setting": "oracle_gold"})
    dump_preds(
        Path(args.preds_out).with_name(Path(args.preds_out).stem + "_base.jsonl"),
        examples,
        base_preds,
        extra={"setting": "hybrid"},
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

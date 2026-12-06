#!/usr/bin/env python3
"""Cross-encoder rerank of a frozen top-100 pool down to k, then S1 generate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

try:
    import unsloth  # noqa: F401
except Exception:
    pass

from posttrain.data.corpus import load_jsonl
from posttrain.data.docstore import JsonlDocStore
from posttrain.eval.preds import dump_preds
from posttrain.eval.protocol import MAX_NEW_TOKENS
from posttrain.eval.qa import eval_qa
from posttrain.generate.prompts import format_rag_prompt
from posttrain.generate.run import generate_answer, load_generator
from posttrain.retrieve.rerank import order_by_scores, pair_texts, retrieval_pack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--retriever", default="hybrid")
    parser.add_argument("--pool-k", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--reranker", default="BAAI/bge-reranker-base")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tag", default="rerank_hybrid")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    examples = load_jsonl(args.eval_examples)
    blob = json.loads(Path(args.cache).read_text(encoding="utf-8"))
    cached = (blob.get("retrieved") or {}).get(args.retriever)
    if not cached:
        raise SystemExit(f"cache missing {args.retriever}")
    store = JsonlDocStore.build(args.corpus)

    from sentence_transformers import CrossEncoder

    t_rr = time.time()
    reranker = CrossEncoder(args.reranker)
    chosen: dict[str, list[str]] = {}
    for ex in examples:
        ids = (cached.get(ex["id"]) or [])[: args.pool_k]
        passages = []
        for doc_id in ids:
            row = store.get(doc_id)
            passages.append(
                {
                    "title": (row or {}).get("title") or doc_id,
                    "text": (row or {}).get("text") or "",
                }
            )
        pairs = pair_texts(ex["question"], passages)
        if not pairs:
            chosen[ex["id"]] = []
            continue
        scores = reranker.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
        scores = [float(s) for s in scores]
        chosen[ex["id"]] = order_by_scores(ids, scores, args.k)
    rerank_sec = time.time() - t_rr
    ret = retrieval_pack(examples, chosen, k=args.k)
    print(json.dumps({"retrieval": ret, "rerank_sec": rerank_sec}), flush=True)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    Path(f"artifacts/{args.tag}_ids.json").write_text(json.dumps({"retrieved": chosen}), encoding="utf-8")
    del reranker
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass

    qa = {"em": 0.0, "f1": 0.0}
    gen_sec = 0.0
    if not args.skip_generate:
        model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
        print(f"loading generator adapter={args.adapter}", flush=True)
        model, tokenizer = load_generator(model_id, adapter=args.adapter)
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda x, **kw: x  # noqa: E731
        preds = {}
        t0 = time.time()
        for ex in tqdm(examples, desc=args.tag):
            passages = []
            for doc_id in chosen[ex["id"]]:
                row = store.get(doc_id)
                passages.append(
                    {
                        "title": (row or {}).get("title") or doc_id,
                        "text": (row or {}).get("text") or "",
                    }
                )
            preds[ex["id"]] = generate_answer(
                model,
                tokenizer,
                format_rag_prompt(ex["question"], passages),
                max_new_tokens=args.max_new_tokens,
            )
        gen_sec = time.time() - t0
        qa = eval_qa(examples, preds)
        dump_preds(
            Path("artifacts") / f"{args.tag}_preds.jsonl",
            examples,
            preds,
            extra={"tag": args.tag, "reranker": args.reranker, "k": args.k},
        )

    payload = {
        "tag": args.tag,
        "adapter": args.adapter,
        "reranker": args.reranker,
        "pool_retriever": args.retriever,
        "pool_k": args.pool_k,
        "k": args.k,
        "em": qa["em"],
        "f1": qa["f1"],
        "rerank_sec": rerank_sec,
        "gen_sec": gen_sec,
        **ret,
    }
    Path(f"artifacts/{args.tag}_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

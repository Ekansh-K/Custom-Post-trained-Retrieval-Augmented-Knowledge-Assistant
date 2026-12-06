#!/usr/bin/env python3
"""Generate S1 answers from a frozen retrieval cache at a chosen k."""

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
from posttrain.retrieve.rerank import oracle_promote, retrieval_pack


def load_cache(path: str, retriever: str) -> dict[str, list[str]]:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    retrieved = blob.get("retrieved") or {}
    if retriever not in retrieved:
        raise SystemExit(f"cache missing retriever {retriever}")
    return retrieved[retriever]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--retriever", default="hybrid")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--mode", choices=("as_is", "oracle_promote"), default="as_is")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    examples = load_jsonl(args.eval_examples)
    cached = load_cache(args.cache, args.retriever)
    store = JsonlDocStore.build(args.corpus)
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]

    chosen: dict[str, list[str]] = {}
    for ex in examples:
        ids = cached.get(ex["id"]) or []
        if args.mode == "oracle_promote":
            chosen[ex["id"]] = oracle_promote(ids, ex.get("gold_titles") or [], k=args.k)
        else:
            chosen[ex["id"]] = ids[: args.k]

    ret = retrieval_pack(examples, chosen, k=args.k)
    print(json.dumps({"retrieval": ret}), flush=True)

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
            model, tokenizer, format_rag_prompt(ex["question"], passages), max_new_tokens=args.max_new_tokens
        )
    qa = eval_qa(examples, preds)
    payload = {
        "tag": args.tag,
        "adapter": args.adapter,
        "retriever": args.retriever,
        "mode": args.mode,
        "k": args.k,
        "em": qa["em"],
        "f1": qa["f1"],
        "sec": time.time() - t0,
        **ret,
    }
    out = Path("artifacts") / f"{args.tag}_metrics.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    dump_preds(
        Path("artifacts") / f"{args.tag}_preds.jsonl",
        examples,
        preds,
        extra={"tag": args.tag, "retriever": args.retriever, "k": args.k, "mode": args.mode},
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

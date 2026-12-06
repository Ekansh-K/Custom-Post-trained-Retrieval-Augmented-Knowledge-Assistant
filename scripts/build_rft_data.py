#!/usr/bin/env python3
"""Sample 8 answers on train hybrid packs; keep EM or high-F1. Train ids only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import unsloth  # noqa: F401
except Exception:
    pass

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.docstore import JsonlDocStore
from posttrain.data.hotpot import parse_example
from posttrain.data.splits import load_id_set
from posttrain.eval.metrics import exact_match
from posttrain.eval.pass_at_k import gold_slice
from posttrain.generate.prompts import format_rag_prompt
from posttrain.generate.run import generate_n_answers_batch, load_generator
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_hybrid
from posttrain.sft.dataset import filter_eval_ids
from posttrain.sft.rft import pick_kept_answer, to_rft_row
from posttrain.data.corpus import save_jsonl


def _run_batch(model, tokenizer, prompts, n, temperature, max_new, prompt_batch: int):
    import torch

    batch = max(1, int(prompt_batch))
    while batch >= 1:
        try:
            out: list[list[str]] = []
            for i in range(0, len(prompts), batch):
                chunk = prompts[i : i + batch]
                out.extend(
                    generate_n_answers_batch(
                        model,
                        tokenizer,
                        chunk,
                        n=n,
                        temperature=temperature,
                        max_new_tokens=max_new,
                    )
                )
            return out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            nxt = max(1, batch // 2)
            print(f"CUDA OOM, prompt-batch {batch} -> {nxt}", flush=True)
            if nxt == batch:
                raise
            batch = nxt
    raise RuntimeError("generate batch failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--out", default="data/rft/hotpot_rft.jsonl")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--g", type=int, default=8)
    parser.add_argument("--min-f1", type=float, default=0.8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt-batch", type=int, default=1)
    parser.add_argument("--drop-zero-gold", action="store_true", default=True)
    args = parser.parse_args()

    domain = load_config(args.config)
    k = int(domain["retrieval"]["k"])
    rrf_k = int(domain["retrieval"]["rrf_k"])
    blocked = load_id_set("data/eval/eval_ids.json", "data/eval/test_ids.json")
    raw = load_dataset(domain["dataset"]["hf_id"], domain["dataset"]["config"], split="train")
    examples = filter_eval_ids([parse_example(row) for row in raw], blocked)

    bundle = IndexBundle.load(args.index_dir)
    store = JsonlDocStore.build(args.corpus)
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(domain["retrieval"]["embedder"])

    def passages_for(doc_ids: list[str]) -> list[dict]:
        out = []
        for doc_id in doc_ids:
            row = store.get(doc_id)
            out.append(
                {
                    "title": (row or {}).get("title") or doc_id,
                    "text": (row or {}).get("text") or "",
                }
            )
        return out

    packs = []
    for ex in examples:
        if len(packs) >= args.max_rows:
            break
        ranking = search_hybrid(bundle, ex["question"], embedder, k, rrf_k=rrf_k)
        ids = [doc_id for doc_id, _ in ranking]
        if args.drop_zero_gold and gold_slice(ids, ex.get("gold_titles") or [], k=k) == "zero":
            continue
        packs.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "answer": ex["answer"],
                "passages": passages_for(ids),
            }
        )
    print(json.dumps({"n_packs": len(packs)}), flush=True)

    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    model, tokenizer = load_generator(model_id, adapter=args.adapter)
    prompts = [format_rag_prompt(p["question"], p["passages"]) for p in packs]
    samples = _run_batch(
        model, tokenizer, prompts, args.g, args.temperature, args.max_new_tokens, args.prompt_batch
    )

    rows = []
    n_em = 0
    n_f1 = 0
    for pack, samp in zip(packs, samples):
        kept = pick_kept_answer(samp, pack["answer"], min_f1=args.min_f1)
        if kept is None:
            continue
        if exact_match(kept, pack["answer"]):
            n_em += 1
        else:
            n_f1 += 1
        rows.append(to_rft_row(pack["question"], pack["passages"], kept, pack["id"]))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.out, rows)
    meta = {
        "n_packs": len(packs),
        "n_kept": len(rows),
        "n_em": n_em,
        "n_high_f1": n_f1,
        "g": args.g,
        "min_f1": args.min_f1,
        "adapter": args.adapter,
        "keep_rate": len(rows) / max(len(packs), 1),
    }
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

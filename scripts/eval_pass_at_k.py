#!/usr/bin/env python3
"""S1 hybrid Pass@G preflight. Batches prompts to fill GPU. Reuses frozen retrieval."""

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
from posttrain.eval.metrics import exact_match, token_f1
from posttrain.eval.pass_at_k import (
    choose_prompt_batch,
    gold_slice,
    majority_vote,
    pass_at_g,
    summarize_pass_rows,
)
from posttrain.generate.prompts import format_rag_prompt
from posttrain.generate.run import generate_n_answers_batch, load_generator


def _vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / (1024**3)
    except Exception:
        pass
    return 24.0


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
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--retrieval", default="artifacts/s0_retrieval.json")
    parser.add_argument("--retriever", default="hybrid")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--g", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt-batch", type=int, default=0, help="0 = pick from GPU VRAM")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="artifacts/s4_pass_at_k.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    k = int(args.k or cfg["retrieval"]["k"])
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    examples = load_jsonl(args.eval_examples)
    payload = json.loads(Path(args.retrieval).read_text(encoding="utf-8"))
    retrieved = payload["retrieved"][args.retriever]
    store = JsonlDocStore.build(args.corpus)

    def passages_for(doc_ids: list[str]) -> list[dict]:
        out = []
        for doc_id in doc_ids:
            row = store.get(doc_id)
            if row is None:
                out.append({"title": doc_id, "text": ""})
            else:
                out.append({"title": row.get("title") or doc_id, "text": row.get("text") or ""})
        return out

    print(f"loading generator adapter={args.adapter}", flush=True)
    t0 = time.time()
    model, tokenizer = load_generator(model_id, adapter=args.adapter)
    try:
        import torch

        emb = model.get_input_embeddings()
        weight = getattr(emb, "weight", None)
        if weight is not None and weight.device.type != "cuda" and torch.cuda.is_available():
            emb.to("cuda")
            print(f"moved embeddings {tuple(weight.shape)} to cuda", flush=True)
    except Exception as exc:
        print(f"embed move skipped: {exc}", flush=True)
    vram = _vram_gb()
    try:
        import psutil

        host_gb = float(psutil.virtual_memory().total) / (1024**3)
    except Exception:
        host_gb = 16.0
    pbatch = int(args.prompt_batch)
    if pbatch <= 0:
        pbatch = 1 if host_gb < 24 else choose_prompt_batch(int(args.g), vram)
    print(
        f"generator ready sec={time.time()-t0:.1f} vram_gb={vram:.1f} "
        f"g={args.g} prompt_batch={pbatch} concurrent={pbatch * args.g}",
        flush=True,
    )

    prompts = []
    meta = []
    for ex in examples:
        doc_ids = retrieved.get(ex["id"]) or []
        prompts.append(format_rag_prompt(ex["question"], passages_for(doc_ids)))
        meta.append((ex, doc_ids))

    t_gen = time.time()
    greedy_lists = _run_batch(
        model, tokenizer, prompts, n=1, temperature=0.0, max_new=args.max_new_tokens, prompt_batch=pbatch
    )
    sample_lists = _run_batch(
        model,
        tokenizer,
        prompts,
        n=int(args.g),
        temperature=float(args.temperature),
        max_new=args.max_new_tokens,
        prompt_batch=pbatch,
    )

    rows = []
    for (ex, doc_ids), greedy_row, samples in zip(meta, greedy_lists, sample_lists):
        greedy = greedy_row[0] if greedy_row else ""
        gold = ex.get("answer") or ""
        n_correct = sum(exact_match(s, gold) for s in samples)
        voted = majority_vote(samples)
        rows.append(
            {
                "id": ex["id"],
                "slice": gold_slice(doc_ids, ex.get("gold_titles") or [], k=k),
                "greedy": greedy,
                "greedy_em": exact_match(greedy, gold),
                "samples": samples,
                "n_correct": n_correct,
                "pass_g": pass_at_g(samples, gold),
                "majority": voted,
                "majority_em": exact_match(voted, gold),
                "majority_f1": token_f1(voted, gold),
            }
        )
    summary = summarize_pass_rows(rows, g=int(args.g))
    summary["model"] = model_id
    summary["adapter"] = args.adapter
    summary["retriever"] = args.retriever
    summary["vram_gb"] = vram
    summary["prompt_batch"] = pbatch
    summary["sec"] = time.time() - t_gen
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    md = out.with_suffix(".md")
    lines = [
        "# Self-consistency / Pass@G",
        "",
        f"Adapter `{args.adapter}`, retriever `{args.retriever}`, G={args.g}, "
        f"temperature={args.temperature}, max_new_tokens={args.max_new_tokens}, "
        f"prompt_batch={pbatch}, vram_gb={vram:.1f}.",
        "",
        "| slice | n | greedy EM | majority EM | Pass@G | maj-greedy |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in ("overall", "all", "partial", "zero"):
        if name not in summary:
            continue
        s = summary[name]
        lines.append(
            f"| {name} | {s['n']} | {s['greedy_em']:.4f} | {s['majority_em']:.4f} | "
            f"{s['pass_at_g']:.4f} | {s['majority_delta']:.4f} |"
        )
    lines.append("")
    overall_maj = summary.get("overall", {}).get("majority_delta")
    if overall_maj is not None and overall_maj >= 0.02:
        lines.append(
            f"Majority vote lifts greedy by {overall_maj:.4f}. Use this at eval. "
            "Do not start Stage 6 until greedy or vote is clearly above S4 0.473."
        )
    elif overall_maj is not None:
        lines.append(
            f"Majority vote delta {overall_maj:.4f} is small. The Pass@G mass is not a stable mode."
        )
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out} {md}", flush=True)


if __name__ == "__main__":
    main()

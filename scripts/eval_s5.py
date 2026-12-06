#!/usr/bin/env python3
"""Stage 5 eval: search-loop adapter vs Stage 4, frozen hybrid first pack."""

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
from posttrain.eval.metrics import title_recall
from posttrain.eval.qa import eval_qa
from posttrain.generate.run import generate_n_answers, load_generator
from posttrain.rl.search_loop import run_search_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s5_search")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--s4-metrics", default="artifacts/s4_metrics.json")
    parser.add_argument("--out", default="artifacts/s5_metrics.json")
    parser.add_argument("--report", default="artifacts/s5_report.md")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-extra-hops", type=int, default=2)
    args = parser.parse_args()

    domain = load_config(args.config)
    k = int(domain["retrieval"]["k"])
    rrf_k = int(domain["retrieval"]["rrf_k"])
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    examples = load_jsonl(args.eval_examples)

    from sentence_transformers import SentenceTransformer

    from posttrain.retrieve.index import IndexBundle
    from posttrain.retrieve.search import search_hybrid

    bundle = IndexBundle.load(args.index_dir)
    store = JsonlDocStore.build(args.corpus)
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

    def retrieve_fn(query: str) -> list[dict]:
        ranking = search_hybrid(bundle, query, embedder, k, rrf_k=rrf_k)
        return passages_for([doc_id for doc_id, _ in ranking])

    print(f"loading generator adapter={args.adapter}", flush=True)
    model, tokenizer = load_generator(model_id, adapter=args.adapter)
    print(f"loaded adapter {args.adapter}", flush=True)

    preds = {}
    first_retrieved = {}
    union_retrieved = {}
    n_hops = 0
    n_search = 0
    t0 = time.time()
    for ex in examples:
        ranking = search_hybrid(bundle, ex["question"], embedder, k, rrf_k=rrf_k)
        first_ids = [doc_id for doc_id, _ in ranking]
        first_retrieved[ex["id"]] = first_ids
        extra_ids = []

        def retrieve_and_log(query: str) -> list[dict]:
            ranking2 = search_hybrid(bundle, query, embedder, k, rrf_k=rrf_k)
            extra_ids.extend(doc_id for doc_id, _ in ranking2)
            return passages_for([doc_id for doc_id, _ in ranking2])

        def generate_fn(prompt: str) -> str:
            return generate_n_answers(
                model, tokenizer, prompt, max_new_tokens=args.max_new_tokens, raw=True
            )[0]

        ep = run_search_episode(
            generate_fn,
            retrieve_and_log,
            ex["question"],
            passages_for(first_ids),
            max_extra_hops=args.max_extra_hops,
            max_new_tokens=args.max_new_tokens,
        )
        preds[ex["id"]] = ep["final_answer"]
        n_hops += ep["hops"]
        n_search += int(ep["hops"] > 0)
        union_retrieved[ex["id"]] = list(dict.fromkeys(first_ids + extra_ids))

    qa = eval_qa(examples, preds)
    first_rec = sum(
        title_recall(first_retrieved[ex["id"]], ex.get("gold_titles") or [], k) for ex in examples
    ) / max(len(examples), 1)
    post_rec = sum(
        title_recall(union_retrieved[ex["id"]], ex.get("gold_titles") or [], len(union_retrieved[ex["id"]]) or 1)
        for ex in examples
    ) / max(len(examples), 1)

    s5 = {
        "hybrid": {
            "retriever": "hybrid+search",
            "recall@10": first_rec,
            "post_search_recall": post_rec,
            "em": qa["em"],
            "f1": qa["f1"],
            "n": qa["n"],
            "mean_extra_hops": n_hops / max(len(examples), 1),
            "frac_searched": n_search / max(len(examples), 1),
            "model": model_id,
            "sec": time.time() - t0,
        }
    }
    Path(args.out).write_text(json.dumps(s5, indent=2), encoding="utf-8")

    s4 = json.loads(Path(args.s4_metrics).read_text(encoding="utf-8"))
    s4h, s5h = s4["hybrid"], s5["hybrid"]
    em_ok = s5h["em"] > s4h["em"]
    f1_ok = s5h["f1"] > s4h.get("f1", 0) and s5h["em"] >= s4h["em"] - 0.01
    gate = "PASS" if (em_ok or f1_ok) else "FAIL"
    lines = [
        "# Stage 5 multi-turn search GRPO",
        "",
        f"Adapter `{args.adapter}` continued from artifacts/s4_grpo. Frozen hybrid first pack, up to 2 extra searches.",
        "",
        "| vs S4 | S4 | S5 |",
        "| --- | --- | --- |",
        f"| hybrid EM | {s4h['em']:.4f} | {s5h['em']:.4f} |",
        f"| hybrid F1 | {s4h['f1']:.4f} | {s5h['f1']:.4f} |",
        f"| first-pack Recall@10 | {s4h['recall@10']:.4f} | {s5h['recall@10']:.4f} |",
        f"| post-search title recall |  | {s5h['post_search_recall']:.4f} |",
        f"| frac searched |  | {s5h['frac_searched']:.4f} |",
        f"| mean extra hops |  | {s5h['mean_extra_hops']:.4f} |",
        "",
        f"Gate: S5 hybrid EM > S4 or (F1 higher and EM within 1 point). **{gate}**.",
        "",
    ]
    if gate == "FAIL":
        lines.append("Keep artifacts/s4_grpo as the generator. Do not start Stage 6 on this adapter.")
        lines.append("")
    Path(args.report).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"gate": gate, "s5_em": s5h["em"], "s4_em": s4h["em"], "frac_searched": s5h["frac_searched"]}))


if __name__ == "__main__":
    main()

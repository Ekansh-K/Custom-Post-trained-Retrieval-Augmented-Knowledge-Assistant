#!/usr/bin/env python3
"""Stage 0 frozen hybrid RAG eval on the locked 4-bit student."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

try:
    import unsloth  # noqa: F401  before transformers
except Exception:
    pass

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.data.docstore import JsonlDocStore
from posttrain.eval.protocol import MAX_NEW_TOKENS, PROMPT_STYLE, warn_if_unfair
from posttrain.eval.preds import dump_preds
from posttrain.eval.qa import citation_support, eval_qa
from posttrain.eval.report import write_report
from posttrain.eval.retrieval import eval_retrieval
from posttrain.generate.prompts import format_closed_book_prompt, format_rag_prompt, format_raft_prompt
from posttrain.generate.run import generate_answer, load_generator
from posttrain.retrieve.index import IndexBundle
from posttrain.retrieve.search import search_bm25, search_dense, search_hybrid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--index-dir", default="data/indexes/hotpot")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--citation-ids", default="data/eval/citation_ids.json")
    parser.add_argument("--report", default="artifacts/s0_report.md")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter dir")
    parser.add_argument(
        "--retrievers",
        default="bm25,dense,hybrid,closed_book",
        help="Comma list: bm25,dense,hybrid,closed_book",
    )
    parser.add_argument("--prompt-style", choices=("rag", "raft"), default=PROMPT_STYLE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--preds-out", default=None, help="JSONL of per-example predictions")
    parser.add_argument(
        "--retrieval-out",
        default="artifacts/s0_retrieval.json",
        help="Where to write retrieved ids (do not clobber s0 unless intended)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    k = int(cfg["retrieval"]["k"])
    rrf_k = int(cfg["retrieval"]["rrf_k"])
    embedder_id = cfg["retrieval"]["embedder"]
    max_new = int(args.max_new_tokens)
    warn = warn_if_unfair(max_new, args.prompt_style)
    if warn:
        print(warn, flush=True)
    prompt_fn = format_raft_prompt if args.prompt_style == "raft" else format_rag_prompt
    ks = (2, 5, 10)

    with open(args.gpu_fit, encoding="utf-8") as f:
        fit = json.load(f)
    model_id = fit["chosen_default"]

    examples = load_jsonl(args.eval_examples)
    with open(args.citation_ids, encoding="utf-8") as f:
        citation_ids = set(json.load(f))
    citation_ex = [ex for ex in examples if ex["id"] in citation_ids]

    bundle = IndexBundle.load(args.index_dir)
    store = JsonlDocStore.build(args.corpus)

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(embedder_id)

    def passages_for(doc_ids: list[str]) -> list[dict]:
        out = []
        for doc_id in doc_ids:
            row = store.get(doc_id)
            if row is None:
                out.append({"title": doc_id, "text": ""})
            else:
                out.append({"title": row.get("title") or doc_id, "text": row.get("text") or ""})
        return out

    wanted = [x.strip() for x in args.retrievers.split(",") if x.strip()]
    retrievers = {
        "bm25": lambda q, kk: search_bm25(bundle, q, kk),
        "dense": lambda q, kk: search_dense(bundle, q, embedder, kk),
        "hybrid": lambda q, kk: search_hybrid(bundle, q, embedder, kk, rrf_k=rrf_k),
    }
    retrievers = {k: v for k, v in retrievers.items() if k in wanted}

    print(f"eval n={len(examples)} citation={len(citation_ex)} model={model_id}", flush=True)
    retrieved_by: dict[str, dict[str, list[str]]] = {}
    rows = []
    t0 = time.time()
    for name, search_fn in retrievers.items():
        t_ret = time.time()
        ret_metrics = eval_retrieval(examples, search_fn, ks=ks)
        retrieved: dict[str, list[str]] = {}
        for ex in examples:
            ranking = search_fn(ex["question"], k)
            retrieved[ex["id"]] = [doc_id for doc_id, _ in ranking]
        retrieved_by[name] = retrieved
        cite = citation_support(citation_ex, retrieved, k=k)
        print(
            f"retrieval {name} recall@10={ret_metrics['recall@10']:.4f} "
            f"hit@10={ret_metrics['hit@10']:.4f} cite={cite:.4f} "
            f"sec={time.time()-t_ret:.1f}",
            flush=True,
        )
        rows.append(
            {
                "retriever": name,
                "recall@2": ret_metrics["recall@2"],
                "recall@5": ret_metrics["recall@5"],
                "recall@10": ret_metrics["recall@10"],
                "hit@10": ret_metrics["hit@10"],
                "em": 0.0,
                "f1": 0.0,
                "citation_support": cite,
                "n": len(examples),
                "n_citation": len(citation_ex),
                "model": model_id,
            }
        )
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    ret_path = Path(args.retrieval_out)
    ret_path.parent.mkdir(parents=True, exist_ok=True)
    ret_path.write_text(
        json.dumps({"rows": rows, "retrieved": {n: retrieved_by[n] for n in retrieved_by}}, indent=2),
        encoding="utf-8",
    )

    model = tokenizer = None
    if not args.skip_generate:
        print("loading generator", flush=True)
        model, tokenizer = load_generator(model_id, adapter=args.adapter)
        print(f"generator ready sec={time.time()-t0:.1f}", flush=True)

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **kw: x  # noqa: E731

    for row in rows:
        name = row["retriever"]
        preds: dict[str, str] = {}
        if model is None:
            continue
        t_gen = time.time()
        for ex in tqdm(examples, desc=f"gen-{name}"):
            prompt = prompt_fn(ex["question"], passages_for(retrieved_by[name][ex["id"]]))
            preds[ex["id"]] = generate_answer(model, tokenizer, prompt, max_new_tokens=max_new)
        qa = eval_qa(examples, preds)
        row["em"] = qa["em"]
        row["f1"] = qa["f1"]
        print(f"qa {name} em={qa['em']:.4f} f1={qa['f1']:.4f} sec={time.time()-t_gen:.1f}", flush=True)
        if args.preds_out:
            dump_preds(
                Path(args.preds_out).with_name(Path(args.preds_out).stem + f"_{name}.jsonl"),
                examples,
                preds,
                extra={"retriever": name, "prompt_style": args.prompt_style},
            )

    if "closed_book" in wanted:
        closed_preds: dict[str, str] = {}
        if model is not None:
            t_gen = time.time()
            for ex in tqdm(examples, desc="gen-closed"):
                prompt = format_closed_book_prompt(ex["question"])
                closed_preds[ex["id"]] = generate_answer(model, tokenizer, prompt, max_new_tokens=max_new)
            print(f"qa closed_book sec={time.time()-t_gen:.1f}", flush=True)
        closed_qa = eval_qa(examples, closed_preds) if closed_preds else {"em": 0.0, "f1": 0.0, "n": len(examples)}
        if args.preds_out and closed_preds:
            dump_preds(
                Path(args.preds_out).with_name(Path(args.preds_out).stem + "_closed_book.jsonl"),
                examples,
                closed_preds,
                extra={"retriever": "closed_book", "prompt_style": "closed_book"},
            )
        rows.append(
            {
                "retriever": "closed_book",
                "recall@2": 0.0,
                "recall@5": 0.0,
                "recall@10": 0.0,
                "hit@10": 0.0,
                "em": closed_qa["em"],
                "f1": closed_qa["f1"],
                "citation_support": 0.0,
                "n": len(examples),
                "n_citation": len(citation_ex),
                "model": model_id,
            }
        )

    write_report(args.report, rows)
    by_name = {r["retriever"]: r for r in rows}
    print(json.dumps(rows, indent=2))
    hybrid = by_name.get("hybrid")
    bm25 = by_name.get("bm25")
    dense = by_name.get("dense")
    if hybrid and bm25 and dense:
        better_r10 = max(bm25["recall@10"], dense["recall@10"])
        if hybrid["recall@10"] + 1e-9 < better_r10:
            print("WARNING: hybrid Recall@10 lost to a single retriever. Check RRF before changing default.")


if __name__ == "__main__":
    main()

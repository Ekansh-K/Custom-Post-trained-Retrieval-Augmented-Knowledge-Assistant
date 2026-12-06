#!/usr/bin/env python3
"""Rescore a Pass@G json with majority vote. No GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain.data.corpus import load_jsonl
from posttrain.eval.metrics import exact_match, token_f1
from posttrain.eval.pass_at_k import majority_vote, pass_at_g, summarize_pass_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="artifacts/s4_pass_at_k.json")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--g", type=int, default=0, help="0 = all samples; else first g")
    parser.add_argument("--out", default="")
    parser.add_argument("--retrieval", default="artifacts/s0_retrieval.json")
    parser.add_argument("--corpus", default="data/processed/corpus.jsonl")
    parser.add_argument("--retriever", default="hybrid")
    args = parser.parse_args()

    from posttrain.data.docstore import JsonlDocStore
    from posttrain.eval.pass_at_k import grounded_pick

    payload = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    gold_by = {ex["id"]: ex.get("answer") or "" for ex in load_jsonl(args.eval_examples)}
    retrieved = json.loads(Path(args.retrieval).read_text(encoding="utf-8"))["retrieved"][args.retriever]
    store = JsonlDocStore.build(args.corpus)
    g_use = int(args.g)
    rows = []
    for row in payload["rows"]:
        gold = gold_by.get(row["id"]) or ""
        samples = list(row.get("samples") or [])
        if g_use > 0:
            samples = samples[:g_use]
        voted = majority_vote(samples)
        doc_ids = retrieved.get(row["id"]) or []
        passages = []
        for doc_id in doc_ids:
            recd = store.get(doc_id)
            passages.append(
                {
                    "title": (recd or {}).get("title") or doc_id,
                    "text": (recd or {}).get("text") or "",
                }
            )
        grounded = grounded_pick(samples, passages)
        rec = dict(row)
        rec["samples"] = samples
        rec["n_correct"] = sum(exact_match(s, gold) for s in samples)
        rec["pass_g"] = pass_at_g(samples, gold)
        rec["majority"] = voted
        rec["majority_em"] = exact_match(voted, gold)
        rec["majority_f1"] = token_f1(voted, gold)
        rec["grounded"] = grounded
        rec["grounded_em"] = exact_match(grounded, gold)
        rows.append(rec)
    g = g_use or (len(rows[0]["samples"]) if rows else 0)
    summary = summarize_pass_rows(rows, g=g)
    summary["source"] = args.pred
    summary["adapter"] = (payload.get("summary") or {}).get("adapter")
    out = Path(args.out) if args.out else Path(args.pred).with_name(
        Path(args.pred).stem + f"_maj{g}.md"
    )
    lines = [
        f"# Majority vote G={g}",
        "",
        f"Source `{args.pred}` adapter `{(payload.get('summary') or {}).get('adapter')}`.",
        "",
        "| slice | n | greedy EM | majority EM | grounded EM | Pass@G |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in ("overall", "all", "partial", "zero"):
        if name not in summary:
            continue
        s = summary[name]
        lines.append(
            f"| {name} | {s['n']} | {s['greedy_em']:.4f} | {s['majority_em']:.4f} | "
            f"{s['grounded_em']:.4f} | {s['pass_at_g']:.4f} |"
        )
    lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

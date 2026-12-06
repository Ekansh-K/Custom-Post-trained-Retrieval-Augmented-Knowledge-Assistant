#!/usr/bin/env python3
"""Build Hotpot eval freeze + open retrieval corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def _load_eval_examples(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    from posttrain.data.hotpot import parse_example

    ds = load_dataset(
        cfg["dataset"]["hf_id"],
        cfg["dataset"]["config"],
        split=cfg["eval"]["split"],
    )
    return [parse_example(row) for row in ds]


def _write_beir_corpus(corpus_path: Path) -> int:
    from datasets import load_dataset

    from posttrain.data.corpus import save_jsonl

    ds = load_dataset("BeIR/hotpotqa", "corpus", split="corpus")

    def _rows():
        for row in ds:
            title = row["title"]
            yield {
                "doc_id": title,
                "title": title,
                "text": row["text"],
            }

    save_jsonl(corpus_path, _rows())
    return len(ds)


def _fallback_union_contexts(cfg: dict) -> list[dict]:
    from datasets import load_dataset

    from posttrain.data.hotpot import build_corpus, parse_example

    train = load_dataset(
        cfg["dataset"]["hf_id"],
        cfg["dataset"]["config"],
        split="train",
    )
    val = load_dataset(
        cfg["dataset"]["hf_id"],
        cfg["dataset"]["config"],
        split="validation",
    )
    examples = [parse_example(row) for row in train] + [
        parse_example(row) for row in val
    ]
    return build_corpus(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "domain.hotpot.yaml"),
    )
    parser.add_argument(
        "--eval-dir",
        default=str(ROOT / "data" / "eval"),
    )
    parser.add_argument(
        "--corpus-path",
        default=str(ROOT / "data" / "processed" / "corpus.jsonl"),
    )
    parser.add_argument(
        "--force-fallback",
        action="store_true",
        help="Skip BEIR and use distractor train+val contexts",
    )
    args = parser.parse_args()

    from posttrain.config import load_config
    from posttrain.data.corpus import save_jsonl
    from posttrain.data.splits import sample_eval_ids

    cfg = load_config(args.config)
    eval_dir = Path(args.eval_dir)
    corpus_path = Path(args.corpus_path)

    print("Loading Hotpot distractor validation…")
    examples = _load_eval_examples(cfg)
    sampled = sample_eval_ids(
        examples,
        n_items=int(cfg["eval"]["n_items"]),
        n_citation=int(cfg["eval"]["n_citation"]),
        seed=int(cfg["eval"]["seed"]),
    )
    eval_ids = sampled["eval_ids"]
    citation_ids = sampled["citation_ids"]
    by_id = {ex["id"]: ex for ex in examples}
    eval_examples = [by_id[i] for i in eval_ids]

    _write_json(eval_dir / "eval_ids.json", eval_ids)
    _write_json(eval_dir / "citation_ids.json", citation_ids)
    save_jsonl(eval_dir / "eval_examples.jsonl", eval_examples)
    _write_json(
        eval_dir / "eval_meta.json",
        {
            "seed": int(cfg["eval"]["seed"]),
            "n_items": len(eval_ids),
            "n_citation": len(citation_ids),
            "split": cfg["eval"]["split"],
            "dataset": cfg["dataset"]["hf_id"],
            "config": cfg["dataset"]["config"],
        },
    )
    print(f"Wrote eval freeze: {len(eval_ids)} ids, {len(citation_ids)} citation")

    corpus_source = "beir_hotpotqa"
    n_documents = 0
    if args.force_fallback:
        print("Building fallback corpus from distractor train+val contexts…")
        corpus = _fallback_union_contexts(cfg)
        save_jsonl(corpus_path, corpus)
        corpus_source = "union_contexts"
        n_documents = len(corpus)
    else:
        try:
            print("Loading BeIR/hotpotqa corpus…")
            n_documents = _write_beir_corpus(corpus_path)
        except Exception as exc:  # noqa: BLE001 — fallback is intentional
            print(f"BEIR load failed ({type(exc).__name__}: {exc})")
            print("Falling back to distractor train+val contexts…")
            corpus = _fallback_union_contexts(cfg)
            save_jsonl(corpus_path, corpus)
            corpus_source = "union_contexts"
            n_documents = len(corpus)

    sidecar = {
        "corpus_source": corpus_source,
        "n_documents": n_documents,
        "path": str(corpus_path),
    }
    _write_json(corpus_path.with_suffix(".meta.json"), sidecar)
    print(f"Corpus source={corpus_source} n_documents={n_documents}")
    print(f"Wrote {corpus_path}")


if __name__ == "__main__":
    main()

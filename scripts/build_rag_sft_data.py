#!/usr/bin/env python3
"""Hotpot distractor train -> RAG-context SFT jsonl (eval prompt, short answers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.hotpot import parse_example
from posttrain.data.splits import load_id_set
from posttrain.sft.raft import build_rag_context_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--raft-config", default="configs/raft.yaml")
    parser.add_argument("--eval-ids", action="append", default=None)
    parser.add_argument("--out", default="data/rag_sft/hotpot_rag_sft.jsonl")
    args = parser.parse_args()

    domain = load_config(args.config)
    raft = load_config(args.raft_config)
    raw = load_dataset(domain["dataset"]["hf_id"], domain["dataset"]["config"], split="train")
    examples = [parse_example(row) for row in raw]
    id_paths = args.eval_ids or ["data/eval/eval_ids.json", "data/eval/test_ids.json"]
    eval_ids = load_id_set(*id_paths)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = build_rag_context_jsonl(
        examples,
        args.out,
        eval_ids=eval_ids,
        n_distract=int(raft["n_distract"]),
        max_rows=int(raft["max_rows"]),
        seed=int(raft["seed"]),
    )
    sidecar = Path(args.out).with_suffix(".meta.json")
    sidecar.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out, **stats}))


if __name__ == "__main__":
    main()

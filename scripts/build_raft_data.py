#!/usr/bin/env python3
"""Hotpot distractor train -> RAFT SFT jsonl (gold+distract packs, templated CoT)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.hotpot import parse_example
from posttrain.generate.prompts import format_raft_prompt
from posttrain.sft.raft import build_raft_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--raft-config", default="configs/raft.yaml")
    parser.add_argument("--eval-ids", default="data/eval/eval_ids.json")
    parser.add_argument("--out", default="data/s3/hotpot_raft.jsonl")
    args = parser.parse_args()

    domain = load_config(args.config)
    raft = load_config(args.raft_config)
    raw = load_dataset(domain["dataset"]["hf_id"], domain["dataset"]["config"], split="train")
    examples = [parse_example(row) for row in raw]
    eval_ids = set(json.loads(Path(args.eval_ids).read_text(encoding="utf-8")))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = build_raft_jsonl(
        examples,
        args.out,
        eval_ids=eval_ids,
        n_distract=int(raft["n_distract"]),
        p=float(raft["p"]),
        max_rows=int(raft["max_rows"]),
        seed=int(raft["seed"]),
        prompt_fn=format_raft_prompt,
    )
    sidecar = Path(args.out).with_suffix(".meta.json")
    sidecar.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out, **stats}))


if __name__ == "__main__":
    main()

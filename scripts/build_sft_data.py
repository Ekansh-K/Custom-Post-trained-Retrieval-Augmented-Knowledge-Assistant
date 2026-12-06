#!/usr/bin/env python3
"""Hotpot distractor train -> question-answer SFT jsonl. No passages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.hotpot import parse_example
from posttrain.sft.dataset import build_sft_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--eval-ids", default="data/eval/eval_ids.json")
    parser.add_argument("--out", default="data/sft/hotpot_qa.jsonl")
    parser.add_argument("--max-rows", type=int, default=20000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    raw = load_dataset(ds_cfg["hf_id"], ds_cfg["config"], split="train")
    examples = [parse_example(row) for row in raw]
    eval_ids = set(json.loads(Path(args.eval_ids).read_text(encoding="utf-8")))
    n = build_sft_jsonl(examples, args.out, eval_ids)
    if args.max_rows:
        from posttrain.data.corpus import load_jsonl, save_jsonl

        rows = load_jsonl(args.out)[: args.max_rows]
        save_jsonl(args.out, rows)
        n = len(rows)
    sidecar = Path(args.out).with_suffix(".meta.json")
    sidecar.write_text(
        json.dumps({"n": n, "eval_ids_excluded": len(eval_ids), "max_rows": args.max_rows}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"n": n, "out": args.out}))


if __name__ == "__main__":
    main()

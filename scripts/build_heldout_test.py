#!/usr/bin/env python3
"""500-id Hotpot validation test, disjoint from the locked 300-id dev set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from posttrain.config import load_config
from posttrain.data.corpus import save_jsonl
from posttrain.data.hotpot import parse_example
from posttrain.data.splits import load_id_set, sample_heldout_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/domain.hotpot.yaml")
    parser.add_argument("--eval-ids", default="data/eval/eval_ids.json")
    parser.add_argument("--out-dir", default="data/eval")
    parser.add_argument("--n-items", type=int, default=500)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw = load_dataset(cfg["dataset"]["hf_id"], cfg["dataset"]["config"], split=cfg["eval"]["split"])
    examples = [parse_example(row) for row in raw]
    exclude = load_id_set(args.eval_ids)
    ids = sample_heldout_ids(examples, n_items=args.n_items, exclude=exclude, seed=args.seed)
    by_id = {ex["id"]: ex for ex in examples}
    rows = [by_id[i] for i in ids]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_ids.json").write_text(json.dumps(ids, indent=2), encoding="utf-8")
    save_jsonl(out / "test_examples.jsonl", rows)
    meta = {
        "seed": args.seed,
        "n_items": len(ids),
        "split": cfg["eval"]["split"],
        "dataset": cfg["dataset"]["hf_id"],
        "exclude": str(args.eval_ids),
        "n_exclude": len(exclude),
        "role": "final_test_do_not_tune_on",
    }
    (out / "test_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(ids), "overlap_dev": len(set(ids) & exclude)}))


if __name__ == "__main__":
    main()

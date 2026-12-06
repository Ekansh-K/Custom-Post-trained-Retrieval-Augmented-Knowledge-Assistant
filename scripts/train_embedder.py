#!/usr/bin/env python3
"""Triplet-train bge-small on mined Hotpot hard negatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain.config import load_config
from posttrain.data.corpus import load_jsonl
from posttrain.retrieve.embedder_train import train_triplet_embedder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder-config", default="configs/embedder.yaml")
    parser.add_argument("--triples", default="data/s2/hardneg.jsonl")
    args = parser.parse_args()
    cfg = load_config(args.embedder_config)
    rows = load_jsonl(args.triples)
    out = train_triplet_embedder(
        rows,
        base_id=cfg["base_id"],
        out_dir=cfg["output_dir"],
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg.get("batch_size", 128)),
        lr=float(cfg["lr"]),
        max_seq_len=int(cfg["max_seq_len"]),
        mini_batch_size=int(cfg.get("mini_batch_size", 16)),
        use_hard_neg=bool(cfg.get("use_hard_neg", True)),
        dev_frac=float(cfg.get("dev_frac", 0.1)),
    )
    print(json.dumps({"n_triples": len(rows), "output_dir": str(out)}))


if __name__ == "__main__":
    main()

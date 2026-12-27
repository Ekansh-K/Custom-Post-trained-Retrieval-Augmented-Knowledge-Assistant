#!/usr/bin/env python3
"""Build and verify the full BEIR lexical index, independent of the GPU export."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import SHARD, prepare
from posttrain.retrieve.beir_bm25 import build_bm25


if __name__ == "__main__":
    source = ROOT / "data/processed/beir_hotpot_v1"
    meta = prepare(ROOT / "data/raw/beir_hotpotqa" / SHARD,
                   ROOT / "data/processed/hotpot_qdrant_v1/dev.json", source)
    result = build_bm25(source / "corpus.jsonl", meta, ROOT / "data/indexes/beir_hotpot_v1/bm25")
    print(json.dumps(result, indent=2))

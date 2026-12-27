#!/usr/bin/env python3
"""Prepare only the full BEIR HotpotQA corpus for a separate retrieval index."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import DATASET, REVISION, SHARD, prepare


def main():
    raw = ROOT / "data/raw/beir_hotpotqa"
    if not (raw / SHARD).exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION,
                        local_dir=raw, token=False)
    processed = ROOT / "data/processed"
    meta = prepare(raw / SHARD, processed / "hotpot_qdrant_v1/dev.json", processed / "beir_hotpot_v1")
    print(json.dumps({**meta, "excluded_blank_text": len(meta["excluded_blank_text"])}, indent=2))


if __name__ == "__main__":
    main()

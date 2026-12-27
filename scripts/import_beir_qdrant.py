#!/usr/bin/env python3
"""Read back each full-corpus Qdrant batch before marking the collection ready."""
import argparse
import json
from pathlib import Path
import sys

import httpx
from qdrant_client import QdrantClient
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import SHARD, prepare
from posttrain.retrieve.beir_qdrant import import_shards
from posttrain.retrieve.embedding import EmbeddingRecipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Wait for each pending export shard")
    args = parser.parse_args()
    root = ROOT / "data/indexes/beir_hotpot_v1"
    cfg = yaml.safe_load((ROOT / "configs/qdrant.hotpot.yaml").read_bytes())
    meta = prepare(ROOT / "data/raw/beir_hotpotqa" / SHARD,
                   ROOT / "data/processed/hotpot_qdrant_v1/dev.json", ROOT / "data/processed/beir_hotpot_v1")
    run = json.loads((root / "run.json").read_bytes())
    if (run["source"] != meta["fingerprint"] or run["count"] != meta["n_documents"]
            or run["embedding_recipe"] != EmbeddingRecipe.from_config(cfg["embedding"]).to_dict()
            or run["dimension"] != 384 or run["distance"] != "Dot"):
        raise ValueError("Unexpected export identity")
    if not args.follow and not (root / "catalog.json").is_file():
        raise ValueError("Complete the dense export first or specify --follow")
    url = cfg["qdrant"]["url"]
    client = QdrantClient(url=url, timeout=120)
    try:
        with httpx.Client(base_url=url, timeout=120, trust_env=False) as http:
            report = import_shards(client, http, root, run, cfg["qdrant"], follow=args.follow)
            print(json.dumps(report, indent=2))
    finally:
        client.close()

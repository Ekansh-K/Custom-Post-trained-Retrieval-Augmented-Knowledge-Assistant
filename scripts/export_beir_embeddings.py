#!/usr/bin/env python3
"""Export the BEIR corpus with the existing Qwen crop and BGE encoder, without Docker."""
import argparse
import json
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import SHARD, prepare
from posttrain.retrieve.beir_export import export_shards
from posttrain.retrieve.embedding import BgeEncoder, EmbeddingRecipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-shards", type=int, help="Verify or build only the first N shards")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/qdrant.hotpot.yaml").read_bytes())["embedding"]
    recipe = EmbeddingRecipe.from_config(cfg)
    processed = ROOT / "data/processed"
    source = processed / "beir_hotpot_v1"
    meta = prepare(ROOT / "data/raw/beir_hotpotqa" / SHARD, processed / "hotpot_qdrant_v1/dev.json", source)
    encoder = tokenizer = None

    def encode(rows):
        nonlocal encoder, tokenizer
        from transformers import AutoTokenizer
        from posttrain.rl.env_upgrade import crop_corpus_passages

        if encoder is None:
            tokenizer = AutoTokenizer.from_pretrained(recipe.crop_model_id, revision=recipe.crop_revision,
                                                      trust_remote_code=False)
            encoder = BgeEncoder(recipe, device=cfg["device"], batch_size=cfg["batch_size"])
        docs = list(crop_corpus_passages(rows, tokenizer, recipe.passage_tokens).values())
        return docs, encoder.documents(docs)

    started = time.perf_counter()
    result = export_shards(source / "corpus.jsonl", meta, ROOT / "data/indexes/beir_hotpot_v1",
                           recipe.to_dict(), encode, limit=args.limit_shards)
    result["seconds_after_source_check"] = time.perf_counter() - started
    if encoder is not None and cfg["device"].startswith("cuda"):
        import torch

        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(cfg["device"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

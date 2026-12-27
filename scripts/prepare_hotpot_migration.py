#!/usr/bin/env python3
"""Download the pinned HotpotQA training shards and freeze the migration snapshot."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.hotpot_migration import DATASET_ID, DATASET_REVISION, TRAIN_FILES, reconstruct
from posttrain.retrieve.snapshot import file_digest, write_json


def main():
    import pyarrow.parquet as pq
    import yaml
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    paths = [Path(hf_hub_download(DATASET_ID, name, repo_type="dataset", revision=DATASET_REVISION,
                                 local_dir=ROOT / cfg["source_dir"])) for name in TRAIN_FILES]

    def rows():
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                yield from batch.to_pylist()

    reserved_paths = [ROOT / "data/eval/eval_ids.json", ROOT / "data/eval/test_ids.json"]
    excluded = {i for p in reserved_paths for i in json.loads(p.read_text(encoding="utf-8"))}
    result = reconstruct(rows, corpus_size=cfg["corpus_size"], dev_size=cfg["dev_size"], excluded_ids=excluded)
    result["manifest"]["source_file_sha256"] = {name: file_digest(path) for name, path in zip(TRAIN_FILES, paths)}
    result["manifest"]["reserved_file_sha256"] = {str(p.relative_to(ROOT)): file_digest(p) for p in reserved_paths}
    out = ROOT / cfg["snapshot_dir"]
    for key in ("corpus", "dev", "manifest"):
        target = out / f"{key}.json"
        if target.exists() and json.loads(target.read_text(encoding="utf-8")) != result[key]:
            raise ValueError(f"Refusing to overwrite a different snapshot: {target}")
    for key in ("corpus", "dev", "manifest"):
        write_json(out / f"{key}.json", result[key])
    print(json.dumps(result["manifest"], indent=2))


if __name__ == "__main__":
    main()

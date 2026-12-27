#!/usr/bin/env python3
"""Import an existing vector artifact into file-backed Qdrant for notebook runtimes."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml
from qdrant_client import QdrantClient
from posttrain.retrieve.qdrant import QdrantIndex, load_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if "path" not in cfg["qdrant"] or cfg["qdrant"].get("url"):
        parser.error("This command requires a Qdrant path without a URL")
    root = ROOT / cfg["index_dir"]
    manifest, docs = load_artifact(root)
    client = QdrantClient(path=str(ROOT / cfg["qdrant"]["path"]))
    try:
        index = QdrantIndex(client, manifest["collection"], manifest, docs)
        report = index.import_vectors(np.load(root / "vectors.npy", allow_pickle=False),
            progress_path=root / "local_import_progress.json")
        print(report)
    finally:
        client.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Back up Qdrant, restore into a separate collection, and optionally test a restart."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
import numpy as np
from qdrant_client import QdrantClient
import yaml

from posttrain.retrieve.qdrant import QdrantIndex, load_artifact
from posttrain.retrieve.snapshot import file_digest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    parser.add_argument("--restart", action="store_true", help="Restart only this Compose project's Qdrant service")
    parser.add_argument("--snapshot", type=Path, help="Restore an existing local snapshot instead of creating one")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    root = ROOT / cfg["index_dir"]
    manifest, docs = load_artifact(root)
    vectors = np.load(root / "vectors.npy", allow_pickle=False)
    url = cfg["qdrant"]["url"]
    client = QdrantClient(url=url, timeout=120)
    try:
        index = QdrantIndex(client, manifest["collection"], manifest, docs)
        index.check_collection()
        index.verify_vectors(vectors)
        probes = vectors[:4]
        before = [index.search_vector(q, 10, exact=True) for q in probes]
        if args.snapshot:
            path = args.snapshot.resolve(strict=True)
        else:
            snapshot = client.create_snapshot(index.collection, wait=True)
            path = root / "backups" / snapshot.name
            path.parent.mkdir(parents=True, exist_ok=True)
            address = f"{url}/collections/{quote(index.collection, safe='')}/snapshots/{quote(snapshot.name, safe='')}"
            tmp = path.with_suffix(path.suffix + ".tmp")
            with httpx.stream("GET", address, timeout=120) as response:
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for chunk in response.iter_bytes():
                        stream.write(chunk)
            tmp.replace(path)
        checksum = file_digest(path)
        restored_name = manifest["collection"] + "_restore_" + checksum[:12]
        if not client.collection_exists(restored_name):
            with path.open("rb") as stream:
                client.http.snapshots_api.recover_from_uploaded_snapshot(
                    collection_name=restored_name, snapshot=stream, checksum=checksum, wait=True)
        restored = QdrantIndex(client, restored_name, manifest, docs)
        restored.check_collection()
        restored.verify_vectors(vectors)
        if [restored.search_vector(q, 10, exact=True) for q in probes] != before:
            raise ValueError("Restored snapshot search differs from the original")
        restarted = False
        if args.restart:
            client.close()
            subprocess.run(["docker", "compose", "restart", "qdrant"], cwd=ROOT, check=True)
            deadline = time.monotonic() + 45
            while True:
                try:
                    with httpx.Client(timeout=2) as http:
                        http.get(url + "/readyz").raise_for_status()
                    break
                except httpx.HTTPError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Qdrant did not become ready after restart")
                    time.sleep(1)
            client = QdrantClient(url=url, timeout=120)
            index = QdrantIndex(client, manifest["collection"], manifest, docs)
            index.check_collection()
            index.verify_vectors(vectors)
            if [index.search_vector(q, 10, exact=True) for q in probes] != before:
                raise ValueError("Search changed after Qdrant restart")
            restarted = True
        report = {"collection": manifest["collection"], "index_fingerprint": manifest["index_fingerprint"],
                  "snapshot_path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                  "snapshot_bytes": path.stat().st_size, "snapshot_sha256": checksum,
                  "restored_collection": restored_name, "all_payloads_and_vectors_verified": len(docs),
                  "exact_search_probes_identical": True, "restart_verified": restarted,
                  "retained_restore_collection": True}
        write_json(ROOT / "artifacts/qdrant_migration_storage.json", report)
        print(json.dumps(report, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()

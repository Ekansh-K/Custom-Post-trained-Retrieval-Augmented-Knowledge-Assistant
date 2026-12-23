"""Resume a bounded-memory dense export in BEIR source order."""
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from posttrain.retrieve.qdrant import checked_vectors
from posttrain.retrieve.snapshot import digest, file_digest, validate_docs, write_json


def export_shards(corpus: Path, meta, out: Path, recipe, encode, *, shard_size=4096, limit=None):
    """Publish a catalog only after every shard has passed verification."""
    if shard_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Shard size and limit must be positive")
    count = meta["n_documents"]
    identity = {"schema_version": 1, "source": meta["fingerprint"], "count": count,
                "embedding_recipe": recipe, "shard_size": shard_size, "dimension": 384,
                "distance": "Dot"}
    out.mkdir(parents=True, exist_ok=True)
    run = out / "run.json"
    if run.exists():
        if json.loads(run.read_bytes()) != identity:
            raise ValueError("Export settings changed. Use a separate directory.")
    elif any(p.name != "bm25" for p in out.iterdir()):
        raise ValueError("Existing export has no run identity")
    else:
        write_json(run, identity)

    fingerprints = []
    reused = 0
    with corpus.open("rb") as stream:
        for start in range(0, count, shard_size):
            if limit is not None and len(fingerprints) >= limit:
                break
            size = min(shard_size, count - start)
            path = out / f"{start:08d}"
            lines = list(islice(stream, size))
            if len(lines) != size:
                raise ValueError("Truncated BEIR corpus")
            expected = {"run": digest(identity), "start": start, "count": size}
            if path.exists():
                reused += size
            else:
                rows = [json.loads(line) for line in lines]
                validate_docs(rows)
                docs, vectors = encode(rows)
                if [d["title"] for d in docs] != [r["title"] for r in rows]:
                    raise ValueError("Cropped passage order changed")
                validate_docs(docs)
                vectors = checked_vectors(vectors, rows=size, dimension=identity["dimension"])
                with TemporaryDirectory(dir=out) as tmp:
                    stage = Path(tmp) / "shard"
                    stage.mkdir()
                    write_json(stage / "documents.json", docs)
                    np.save(stage / "vectors.npy", vectors, allow_pickle=False)
                    record = {**expected, "documents_sha256": file_digest(stage / "documents.json"),
                              "vectors_sha256": file_digest(stage / "vectors.npy")}
                    write_json(stage / "manifest.json", {**record, "fingerprint": digest(record)})
                    stage.rename(path)
            saved = json.loads((path / "manifest.json").read_bytes())
            fingerprint = saved.pop("fingerprint")
            if (fingerprint != digest(saved) or any(saved[k] != v for k, v in expected.items())
                    or file_digest(path / "documents.json") != saved["documents_sha256"]
                    or file_digest(path / "vectors.npy") != saved["vectors_sha256"]):
                raise ValueError(f"Shard verification failed at row {start}")
            fingerprints.append(fingerprint)
            print(f"Verified {start + size} / {count} passages", flush=True)
        completed = min(len(fingerprints) * shard_size, count)
        if completed == count:
            if stream.read(1):
                raise ValueError("Unexpected extra BEIR rows")
            catalog = {**identity, "shards": fingerprints}
            catalog["fingerprint"] = digest(catalog)
            target = out / "catalog.json"
            if target.exists() and json.loads(target.read_bytes()) != catalog:
                raise ValueError("Existing catalog differs from verified shards")
            write_json(target, catalog)
    return {"verified": completed, "reused": reused, "total": count, "complete": completed == count,
            "verified_shards_sha256": digest(fingerprints)}

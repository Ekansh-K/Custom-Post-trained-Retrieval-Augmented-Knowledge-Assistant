"""Stream verified dense shards into a dedicated, initially unready collection."""
import hashlib
import io
import json
from pathlib import Path
import time

import httpx
import numpy as np
from qdrant_client import models

from posttrain.retrieve.qdrant import checked_vectors, point_id
from posttrain.retrieve.snapshot import digest, validate_docs, write_json

try:
    from orjson import loads as load_documents
except ImportError:
    load_documents = json.loads


def collection_name(run):
    return "beir_hotpot_v1_" + digest(run)[:16]


def read_shard(root, run, start):
    path = root / f"{start:08d}"
    record = json.loads((path / "manifest.json").read_bytes())
    fingerprint = record.pop("fingerprint")
    size = min(run["count"] - start, run["shard_size"])
    if (digest(record) != fingerprint or record["run"] != digest(run)
            or record["start"] != start or record["count"] != size):
        raise ValueError(f"Invalid dense shard at {start}")

    def verified_bytes(name, expected):
        # Decode the exact bytes we verified, even if the file is replaced during a request.
        data = (path / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Invalid dense shard at {start}")
        return data

    docs = load_documents(verified_bytes("documents.json", record["documents_sha256"]))
    validate_docs(docs)
    if len(docs) != size:
        raise ValueError("Invalid shard document count")
    with io.BytesIO(verified_bytes("vectors.npy", record["vectors_sha256"])) as source:
        vectors = checked_vectors(np.load(source, allow_pickle=False), rows=size, dimension=run["dimension"])
    return fingerprint, docs, vectors


def verify_catalog(root, run, fingerprints):
    catalog = json.loads((root / "catalog.json").read_bytes())
    expected = {**run, "shards": fingerprints}
    if catalog != {**expected, "fingerprint": digest(expected)}:
        raise ValueError("The completed export and imported shards differ")
    return catalog["fingerprint"]


def check_schema(info, run):
    params = info.config.params.vectors
    if (not isinstance(params, models.VectorParams) or params.size != run["dimension"]
            or params.distance != models.Distance.DOT
            or (info.config.metadata or {}).get("run") != digest(run)):
        raise ValueError("Qdrant collection identity or vector schema mismatch")


class BulkPoints:
    """Use Qdrant's batch REST format so vectors need no Python per-point models."""
    def __init__(self, http, name):
        self.http = http
        self.path = f"/collections/{name}/points"

    def request(self, method, suffix, body):
        import orjson

        data = orjson.dumps(body, option=orjson.OPT_SERIALIZE_NUMPY)
        for attempt in range(5):
            try:
                response = self.http.request(method, self.path + suffix, content=data,
                                             headers={"Content-Type": "application/json"})
                response.raise_for_status()
                return orjson.loads(response.content)["result"]
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (429, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def sync(self, start, docs, vectors, *, existing, read_only):
        ids = [point_id(d["title"]) for d in docs]
        payloads = [{**d, "corpus_order": start + i} for i, d in enumerate(docs)]

        def matches():
            points = self.request("POST", "", {"ids": ids, "with_payload": True, "with_vector": True})
            found = {p["id"]: p for p in points}
            if not all(pid in found and found[pid]["payload"] == p for pid, p in zip(ids, payloads)):
                return False
            return np.array_equal(np.asarray([found[pid]["vector"] for pid in ids], dtype=np.float32), vectors)

        if (existing or read_only) and matches():
            return 0
        if read_only:
            raise ValueError(f"Ready collection failed readback at {start}")
        result = self.request("PUT", "?wait=true", {"batch": {
            "ids": ids, "payloads": payloads, "vectors": vectors}})
        if result["status"] != "completed" or not matches():
            raise ValueError(f"Qdrant readback failed at {start}")
        return len(ids)


def import_shards(client, http, root: Path, run, settings, *, follow=False):
    name = collection_name(run)
    metadata = {"run": digest(run), "ready": False}
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=models.VectorParams(
            size=run["dimension"], distance=models.Distance.DOT, on_disk=True),
            on_disk_payload=True, metadata=metadata,
            hnsw_config=models.HnswConfigDiff(m=settings["hnsw_m"], ef_construct=settings["ef_construct"],
                full_scan_threshold=settings["full_scan_threshold"], on_disk=True, max_indexing_threads=4),
            optimizers_config=models.OptimizersConfigDiff(default_segment_number=4, max_segment_size=384000,
                indexing_threshold=96000, max_optimization_threads=1))
    info = client.get_collection(name)
    check_schema(info, run)
    read_only = info.config.metadata.get("ready", False)
    existing = bool(info.points_count)
    points = BulkPoints(http, name)
    size, total = run["shard_size"], run["count"]
    batch_size = settings["batch_size"]
    written, fingerprints = 0, []
    progress = root / "import_progress.json"
    for start in range(0, total, size):
        path = root / f"{start:08d}"
        while follow and not path.exists():
            time.sleep(5)
        fingerprint, docs, vectors = read_shard(root, run, start)
        for i in range(0, len(docs), batch_size):
            written += points.sync(start + i, docs[i:i+batch_size], vectors[i:i+batch_size],
                                   existing=existing, read_only=read_only)
        fingerprints.append(fingerprint)
        verified = start + len(docs)
        write_json(progress, {**metadata, "verified": verified, "total": total, "written": written})
        print(f"Verified {verified} / {total} Qdrant points", flush=True)
    while follow and not (root / "catalog.json").is_file():
        time.sleep(2)
    fingerprint = verify_catalog(root, run, fingerprints)
    info = client.get_collection(name)
    check_schema(info, run)
    # Every expected UUID was read back. Exact cardinality excludes any extras.
    if client.count(name, exact=True).count != total:
        raise ValueError("Unexpected Qdrant point count")
    final = {**metadata, "ready": True, "catalog": fingerprint}
    if not read_only:
        client.update_collection(name, metadata=final)
    if client.get_collection(name).config.metadata != final:
        raise ValueError("Qdrant metadata differs from the verified export")
    report = {**final, "collection": name, "verified": total, "written": written,
              "verified_existing": total - written, "qdrant_version": client.info().version}
    write_json(progress, report)
    write_json(root / "import_report.json", report)
    return report

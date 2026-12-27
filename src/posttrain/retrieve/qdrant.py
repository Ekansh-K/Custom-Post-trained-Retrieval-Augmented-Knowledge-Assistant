"""Immutable, resumable Qdrant dense indexes for the title-based HotpotQA pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.local.qdrant_local import QdrantLocal

from posttrain.retrieve.snapshot import corpus_digest, digest, file_digest, validate_docs, write_json

POINT_NAMESPACE = uuid.UUID("59747c59-8188-59a7-990b-0521368e1847")


def point_id(doc_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, doc_id))


def vector_hash(vector) -> str:
    return hashlib.sha256(np.asarray(vector, dtype="<f4").tobytes()).hexdigest()


def checked_vectors(vectors, *, rows=None, dimension=None) -> np.ndarray:
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or not a.size or (rows is not None and len(a) != rows):
        raise ValueError("Vector matrix has the wrong shape")
    if dimension is not None and a.shape[1] != dimension:
        raise ValueError("Vector dimension mismatch")
    if not np.isfinite(a).all() or (np.linalg.norm(a, axis=1) == 0).any():
        raise ValueError("Vectors must be finite and nonzero")
    return a


def load_artifact(root: Path, *, verify_vectors=True):
    root = Path(root)
    manifest = json.loads((root / "artifact.json").read_text(encoding="utf-8"))
    docs = json.loads((root / "documents.json").read_text(encoding="utf-8"))
    validate_docs(docs)
    if corpus_digest(docs) != manifest["cropped_corpus_sha256"]:
        raise ValueError("Cropped corpus checksum mismatch")
    identity = {k: v for k, v in manifest.items() if k != "index_fingerprint"}
    if digest(identity) != manifest["index_fingerprint"]:
        raise ValueError("Index manifest fingerprint mismatch")
    if verify_vectors and file_digest(root / "vectors.npy") != manifest["vectors_sha256"]:
        raise ValueError("Vector artifact checksum mismatch")
    return manifest, docs


class QdrantIndex:
    def __init__(self, client: QdrantClient, collection: str, manifest: dict, docs: list[dict]):
        validate_docs(docs)
        if len(docs) != manifest["count"] or corpus_digest(docs) != manifest["cropped_corpus_sha256"]:
            raise ValueError("Documents do not match the index manifest")
        self.client, self.collection, self.manifest, self.docs = client, collection, manifest, docs
        self.fingerprint = manifest["index_fingerprint"]
        self._ready = False
        self.by_id = {point_id(d["title"]): i for i, d in enumerate(docs)}
        self.filter = models.Filter(must=[models.FieldCondition(
            key="index_fingerprint", match=models.MatchValue(value=self.fingerprint))])

    def _payload(self, i: int, vector) -> dict:
        d = self.docs[i]
        return {"doc_id": d["title"], "title": d["title"], "corpus_order": i,
                "text": d["text"], "body_hash": digest(d["text"]),
                "vector_hash": vector_hash(vector), "index_fingerprint": self.fingerprint}

    def check_collection(self, *, ready=True):
        info = self.client.get_collection(self.collection)
        spec = info.config.params.vectors
        meta = info.config.metadata or {}
        if (not isinstance(spec, models.VectorParams) or spec.size != self.manifest["dimension"]
                or spec.distance != models.Distance.DOT):
            raise ValueError("Qdrant vector schema mismatch")
        if meta.get("index_fingerprint") != self.fingerprint:
            raise ValueError("Qdrant collection belongs to a different corpus or embedding recipe")
        if ready and (not meta.get("ready") or info.points_count != len(self.docs)):
            raise ValueError("Qdrant import is incomplete or its point count changed")
        if ready:
            self._ready = True
        return info

    def _valid(self, point, i, vector):
        return (point is not None and point.payload == self._payload(i, vector)
                and vector_hash(point.vector) == vector_hash(vector))

    def verify_vectors(self, vectors, *, batch_size=256):
        """Read back every payload and vector without modifying the collection."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        a = checked_vectors(vectors, rows=len(self.docs), dimension=self.manifest["dimension"])
        for start in range(0, len(a), batch_size):
            stop = min(start + batch_size, len(a))
            ids = [point_id(d["title"]) for d in self.docs[start:stop]]
            found = {str(p.id): p for p in self.client.retrieve(
                self.collection, ids, with_payload=True, with_vectors=True)}
            if not all(self._valid(found.get(pid), i, a[i]) for i, pid in zip(range(start, stop), ids)):
                raise ValueError("Qdrant payload or vector verification failed")
        found_ids, offset = set(), None
        while True:
            page, offset = self.client.scroll(self.collection, limit=512, offset=offset,
                                               with_payload=False, with_vectors=False)
            found_ids.update(str(p.id) for p in page)
            if offset is None:
                break
        if found_ids != set(self.by_id):
            raise ValueError("Collection has missing or unexpected point IDs; no data was deleted")

    def import_vectors(self, vectors, *, batch_size=256, hnsw_m=16, ef_construct=128,
                       full_scan_threshold=1000, progress_path: Path | None = None) -> dict:
        a = checked_vectors(vectors, rows=len(self.docs), dimension=self.manifest["dimension"])
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        started, written, skipped = time.perf_counter(), 0, 0
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=a.shape[1], distance=models.Distance.DOT),
                hnsw_config=models.HnswConfigDiff(m=hnsw_m, ef_construct=ef_construct,
                                                   full_scan_threshold=full_scan_threshold),
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000),
                metadata={"index_fingerprint": self.fingerprint, "ready": False})
        info = self.check_collection(ready=False)
        # Retry index creation too if an earlier import stopped immediately after collection creation.
        if not isinstance(self.client._client, QdrantLocal) and "index_fingerprint" not in info.payload_schema:
            self.client.create_payload_index(self.collection, "index_fingerprint",
                                             models.PayloadSchemaType.KEYWORD, wait=True)
        self._ready = False
        self.client.update_collection(self.collection, metadata={"index_fingerprint": self.fingerprint, "ready": False})
        for start in range(0, len(a), batch_size):
            stop = min(start + batch_size, len(a))
            ids = [point_id(d["title"]) for d in self.docs[start:stop]]
            existing = {str(p.id): p for p in self.client.retrieve(
                self.collection, ids, with_payload=True, with_vectors=True)}
            points = []
            for i, pid in zip(range(start, stop), ids):
                if self._valid(existing.get(pid), i, a[i]):
                    skipped += 1
                else:
                    points.append(models.PointStruct(id=pid, vector=a[i].tolist(), payload=self._payload(i, a[i])))
            if points:
                for attempt in range(3):
                    try:
                        self.client.upsert(self.collection, points=points, wait=True)
                        break
                    except (ResponseHandlingException, UnexpectedResponse) as error:
                        if isinstance(error, UnexpectedResponse) and error.status_code not in (429, 502, 503, 504):
                            raise
                        if attempt == 2:
                            raise
                        time.sleep(0.5 * 2 ** attempt)
                written += len(points)
            confirmed = {str(p.id): p for p in self.client.retrieve(
                self.collection, ids, with_payload=True, with_vectors=True)}
            if not all(self._valid(confirmed.get(pid), i, a[i]) for i, pid in zip(range(start, stop), ids)):
                raise ValueError("Qdrant batch readback failed")
            if progress_path:
                write_json(progress_path, {"index_fingerprint": self.fingerprint, "verified_through": stop,
                                           "expected_count": len(a), "ready": False})
        self.verify_vectors(a, batch_size=batch_size)
        self.client.update_collection(self.collection, metadata={"index_fingerprint": self.fingerprint, "ready": True})
        self.check_collection()
        report = {"collection": self.collection, "index_fingerprint": self.fingerprint,
                  "count": len(a), "written": written, "verified_existing": skipped,
                  "seconds": time.perf_counter() - started, "ready": True}
        if progress_path:
            write_json(progress_path, report)
        return report

    def search_vector(self, vector, top_k: int, *, exact=False, hnsw_ef=128) -> list[tuple[str, float]]:
        if not self._ready:
            self.check_collection()
        q = checked_vectors(np.asarray(vector)[None, :], dimension=self.manifest["dimension"])[0]
        if top_k < 1:
            raise ValueError("top_k must be positive")
        points = self.client.query_points(self.collection, query=q.tolist(), limit=min(top_k, len(self.docs)),
                                          query_filter=self.filter,
                                          search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef),
                                          with_payload=models.PayloadSelectorInclude(include=["title", "body_hash"]),
                                          with_vectors=False).points
        out = []
        for p in points:
            i = self.by_id.get(str(p.id))
            if i is None or p.payload.get("title") != self.docs[i]["title"] or (
                    p.payload.get("body_hash") != digest(self.docs[i]["text"])):
                raise ValueError("Search returned an unknown or mismatched source passage")
            out.append((self.docs[i]["title"], float(p.score)))
        if len(out) != min(top_k, len(self.docs)):
            raise ValueError("Search returned fewer points than expected; verify index integrity")
        return out

    def fetch(self, titles: list[str]) -> list[dict]:
        ids = [point_id(t) for t in titles]
        points = {str(p.id): p for p in self.client.retrieve(self.collection, ids, with_payload=True)}
        docs = []
        for pid in ids:
            if pid not in self.by_id or pid not in points:
                raise KeyError(f"Missing source ID: {pid}")
            d, payload = self.docs[self.by_id[pid]], points[pid].payload
            if (payload.get("index_fingerprint") != self.fingerprint
                    or payload.get("text") != d["text"] or payload.get("title") != d["title"]):
                raise ValueError("Source passage mismatch")
            docs.append(dict(d))
        return docs


class QdrantDenseRetriever:
    def __init__(self, spec: dict, docs: list[dict]):
        from posttrain.retrieve.embedding import BgeEncoder, EmbeddingRecipe

        root = Path(spec["index_dir"])
        manifest, indexed_docs = load_artifact(root)
        if corpus_digest(docs) != manifest["cropped_corpus_sha256"]:
            raise ValueError("Runtime passages do not match the prepared Qdrant index")
        if spec.get("embedding_recipe", manifest["embedding_recipe"]) != manifest["embedding_recipe"]:
            raise ValueError("Query embedding recipe differs from the index")
        if spec.get("path") and spec.get("url"):
            raise ValueError("Choose a Qdrant path or URL, not both")
        self.client = (QdrantClient(path=spec["path"], force_disable_check_same_thread=True)
                       if spec.get("path") else QdrantClient(
                           url=spec.get("url", "http://127.0.0.1:6333"), timeout=spec.get("timeout", 60)))
        try:
            self.index = QdrantIndex(self.client, spec.get("collection", manifest["collection"]), manifest, indexed_docs)
            self.index.check_collection()
            self.encoder = BgeEncoder(EmbeddingRecipe(**manifest["embedding_recipe"]),
                                      device=spec.get("device", "cuda:0"), batch_size=spec.get("batch_size", 64))
        except Exception:
            self.client.close()
            raise
        self.exact, self.hnsw_ef = spec.get("exact", False), spec.get("hnsw_ef", 128)
        self.encode_seconds = 0.0  # Documents are already encoded in the prepared index.

    def search(self, query: str, top_k: int) -> list[str]:
        return [t for t, _ in self.index.search_vector(self.encoder.query(query), top_k,
                                                       exact=self.exact, hnsw_ef=self.hnsw_ef)]

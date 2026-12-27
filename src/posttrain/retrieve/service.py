"""Shared, single-model retrieval service for the CLI and local API."""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import re
import threading
import time
import uuid

import yaml

from posttrain.retrieve.embedding import EmbeddingRecipe
from posttrain.retrieve.qdrant import load_artifact, point_id
from posttrain.retrieve.snapshot import corpus_digest, digest
from posttrain.rl.env_upgrade import HybridRerankEnvironment
from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker, build_dense_retriever


class RetrievalBusy(Exception):
    """Another request is using the retrieval models."""


class RetrievalUnavailable(Exception):
    """The prepared index or its retrieval models cannot serve a request."""


class SourceNotFound(Exception):
    """The source ID does not belong to this snapshot."""


class RetrievalService:
    def __init__(self, dense, reranker, corpus, documents, manifest, *, baseline_kind, reranker_spec):
        self.dense, self.reranker = dense, reranker
        self.env = HybridRerankEnvironment(corpus, {d["title"]: d for d in documents},
            k=3, pool_k=20, bm25_pool_k=60, dense_pool_k=60, rrf_k=60,
            dense_search_fn=dense.search, rerank_score_fn=reranker.score)
        self._lock = threading.Lock()
        self._closed = False
        recipe = manifest["embedding_recipe"]
        pipeline = {"bm25_candidates": 60, "dense_candidates": 60, "rrf_constant": 60,
                    "rerank_candidates": 20, "passages_returned": 3, "reranker_max_length": 512}
        self._info = {"index_fingerprint": manifest["index_fingerprint"],
            "pipeline_fingerprint": digest([manifest["index_fingerprint"], reranker_spec, pipeline]),
            "baseline_kind": baseline_kind, "document_count": len(documents),
            "embedding": {k: recipe[k] for k in ("model_id", "revision")},
            "reranker": dict(reranker_spec), "retrieval": pipeline, "answer_generation": False}

    def describe(self) -> dict:
        return deepcopy(self._info)

    def ready(self) -> dict:
        if self._closed:
            raise RetrievalUnavailable("Retrieval service is closed")
        try:
            self.dense.index.check_collection()
        except Exception as error:
            raise RetrievalUnavailable("The prepared retrieval index is unavailable") from error
        return {"status": "ready", "index_fingerprint": self._info["index_fingerprint"]}

    def _clear_query_caches(self):
        self.env.bm25_cache.clear()
        self.env.hybrid_cache.clear()
        self.env.rerank_cache.clear()

    @staticmethod
    def _source_link(title: str) -> dict:
        source_id = point_id(title)
        return {"source_id": source_id, "title": title, "source_url": f"/v1/sources/{source_id}"}

    @staticmethod
    def _source(doc: dict) -> dict:
        return {**RetrievalService._source_link(doc["title"]), "text": doc["text"]}

    def _has_title(self, title: str) -> bool:
        return point_id(title) in self.dense.index.by_id

    def related_article(self, response: dict) -> dict | None:
        """Offer a separate reading link without changing what the generator saw."""
        title = response["answer"].strip()
        if (self._closed or response["index_fingerprint"] != self._info["index_fingerprint"]
                or response["abstained"] or len(title) < 2 or title.casefold() in {"yes", "no"}
                or not any(c.isalpha() for c in title) or not self._has_title(title)):
            return None
        passages = response["passages"]
        if any(doc["title"] == title for doc in passages):
            return None
        mention = re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)")
        if any(mention.search(doc["text"]) for doc in passages):
            return self._source_link(title)
        return None

    def source(self, source_id: str) -> dict:
        if self._closed:
            raise RetrievalUnavailable("Retrieval service is closed")
        position = self.dense.index.by_id.get(source_id)
        if position is None:
            raise SourceNotFound(source_id)
        self.ready()
        try:
            title = self.dense.index.docs[position]["title"]
            doc = self.dense.index.fetch([title])[0]
        except Exception as error:
            raise RetrievalUnavailable("Source verification failed") from error
        return {"index_fingerprint": self._info["index_fingerprint"], "source": self._source(doc)}

    @contextmanager
    def inference_session(self):
        """Serialize model work and clear request caches, including failed generation."""
        if not self._lock.acquire(blocking=False):
            raise RetrievalBusy("The retrieval models are busy")
        try:
            self.ready()
            self._clear_query_caches()
            yield self.env
        finally:
            self._clear_query_caches()
            self._lock.release()

    def retrieve(self, query: str, *, question: str | None = None) -> dict:
        started = time.perf_counter()
        with self.inference_session():
            try:
                docs = self.env.retrieve_hybrid_rerank(question or query, query, initial=question is None)
                self.dense.index.fetch([d["title"] for d in docs])
                return {"request_id": str(uuid.uuid4()), "query": query, "question": question or query,
                        "search_type": "initial" if question is None else "followup",
                        "index_fingerprint": self._info["index_fingerprint"],
                        "pipeline_fingerprint": self._info["pipeline_fingerprint"],
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                        "passages": [{**self._source(d), "rank": i} for i, d in enumerate(docs, start=1)]}
            except RetrievalUnavailable:
                raise
            except Exception as error:
                raise RetrievalUnavailable("Retrieval failed") from error

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.dense.client.close()
                self._clear_query_caches()
                self.env.dense_search_fn = None
                self.env.rerank_score_fn = None
                self.dense = self.reranker = None


def load_retrieval_service(config_path: Path, *, project_root: Path) -> RetrievalService:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    manifest, docs = load_artifact(project_root / cfg["index_dir"])
    source = project_root / cfg["snapshot_dir"]
    corpus = json.loads((source / "corpus.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if (corpus_digest(corpus) != manifest["source_corpus_sha256"]
            or source_manifest["corpus_sha256"] != manifest["source_corpus_sha256"]):
        raise ValueError("Source corpus differs from the index")
    recipe = EmbeddingRecipe.from_config(cfg["embedding"]).to_dict()
    if recipe != manifest["embedding_recipe"]:
        raise ValueError("Configured embedding recipe differs from the prepared index")
    reranker_spec = {k: cfg["reranker"][k] for k in ("model_id", "revision")}
    if not re.fullmatch(r"[0-9a-f]{40}", reranker_spec["revision"]):
        raise ValueError("Pin the reranker revision to a full commit hash")
    dense = build_dense_retriever({"dense_backend": "qdrant", "dense_model_id": recipe["model_id"],
        "model": {"model_id": recipe["crop_model_id"], "revision": recipe["crop_revision"]},
        "passage_tokens": recipe["passage_tokens"], "qdrant": {**cfg["qdrant"],
            "index_dir": str(project_root / cfg["index_dir"]), "device": cfg["embedding"]["device"],
            "timeout": 5}}, docs, corpus=corpus)
    try:
        reranker = CrossEncoderReranker(**reranker_spec, device=cfg["embedding"]["device"],
                                       batch_size=cfg["reranker"]["batch_size"], max_length=512)
        if any(reranker.loading_info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("The cross-encoder weights are incomplete")
        return RetrievalService(dense, reranker, corpus, docs, manifest,
            baseline_kind=source_manifest["baseline_kind"], reranker_spec=reranker_spec)
    except Exception:
        dense.client.close()
        raise

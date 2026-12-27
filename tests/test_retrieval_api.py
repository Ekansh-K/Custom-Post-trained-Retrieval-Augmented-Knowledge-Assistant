from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("qdrant_client")
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from posttrain.api.app import BodyLimitMiddleware, MAX_BODY_BYTES, create_app
from posttrain.retrieve.qdrant import QdrantIndex, point_id
from posttrain.retrieve.service import RetrievalService, RetrievalUnavailable
from posttrain.retrieve.snapshot import corpus_digest, digest, write_json


@pytest.fixture
def retrieval(tmp_path):
    docs = [{"title": t, "text": text} for t, text in (
        ("Film", "The Film was directed by Ada."), ("Ada", "Ada was born in 1970."),
        ("River", "A river flows downstream."))]
    corpus = [{**d, "doc_id": d["title"]} for d in docs]
    vectors = np.array([[1, 0, 0], [.8, .6, 0], [0, 0, 1]], dtype=np.float32)
    manifest = {"count": 3, "dimension": 3, "cropped_corpus_sha256": corpus_digest(docs),
                "index_fingerprint": digest(docs),
                "embedding_recipe": {"model_id": "fixture-bge", "revision": "a" * 40}}
    client = QdrantClient(path=str(tmp_path / "db"))
    index = QdrantIndex(client, "fixture", manifest, docs)
    index.import_vectors(vectors)
    dense_calls, rerank_calls = [], []

    def search(query, k):
        dense_calls.append(query)
        vector = [0, 1, 0] if query == "Ada" else [1, 0, 0]
        return [t for t, _ in index.search_vector(vector, k, exact=True)]

    def score(pairs):
        rerank_calls.append(pairs)
        return [float("1970" in text) for _, text in pairs], {}

    dense = SimpleNamespace(index=index, client=client, search=search)
    service = RetrievalService(dense, SimpleNamespace(score=score), corpus, docs, manifest,
        baseline_kind="test_fixture", reranker_spec={"model_id": "fixture-reranker", "revision": "b" * 40})
    yield service, dense_calls, rerank_calls
    service.close()


def test_related_article_requires_a_distinct_mentioned_title(retrieval):
    service, dense_calls, rerank_calls = retrieval
    response = {"index_fingerprint": service.ready()["index_fingerprint"], "abstained": False,
                "answer": "Ada", "passages": [{"title": "Film", "text": "Directed by Ada."}]}
    assert service.related_article(response)["source_id"] == point_id("Ada")
    for change in ({"abstained": True}, {"index_fingerprint": "other"},
                   {"passages": [{"title": "Film", "text": "Adams, xAda and ada."}]},
                   {"answer": "Missing", "passages": [{"title": "Film", "text": "Missing."}]}):
        assert service.related_article({**response, **change}) is None
    assert not dense_calls and not rerank_calls


def test_lifespan_search_source_and_followup(retrieval):
    service, dense_calls, rerank_calls = retrieval
    loads = []

    def factory():
        loads.append(1)
        return service

    app = create_app(service_factory=factory)
    assert loads == []
    with TestClient(app) as http:
        assert loads == [1]
        assert http.get("/healthz").json() == {"status": "ok"}
        assert http.get("/readyz").json()["status"] == "ready"
        info = http.get("/v1/corpus").json()
        assert info["document_count"] == 3 and info["answer_generation"] is False
        first = http.post("/v1/retrieve", json={"query": "  Film birth year?  "})
        assert first.status_code == 200
        body = first.json()
        assert body["search_type"] == "initial" and body["query"] == "Film birth year?"
        assert len(body["passages"]) == 3 and body["elapsed_ms"] >= 0
        assert [p["rank"] for p in body["passages"]] == [1, 2, 3]
        for passage in body["passages"]:
            source = http.get(passage["source_url"]).json()
            assert source["index_fingerprint"] == body["index_fingerprint"]
            assert source["source"] == {k: v for k, v in passage.items() if k != "rank"}
        followup = http.post("/v1/retrieve", json={"query": "Ada", "question": "Film birth year?"})
        assert followup.status_code == 200 and followup.json()["search_type"] == "followup"
        assert rerank_calls[-1][0][0] == "Film birth year?\nSearch query: Ada"
        assert dense_calls == ["Film birth year?", "Ada"]
        assert http.get("/openapi.json").json()["paths"]["/v1/retrieve"]["post"]["requestBody"]
    assert app.state.retrieval is None
    with pytest.raises(RetrievalUnavailable, match="closed"):
        service.ready()


def test_search_interface_assets_and_api_share_the_app(retrieval):
    service, calls, _ = retrieval
    with TestClient(create_app(service_factory=lambda: service)) as http:
        page = http.get("/")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert page.headers["cache-control"] == "no-cache"
        assert 'id="search-form"' in page.text and 'id="source-dialog"' in page.text
        for path, content_type in (("/assets/app.js", "javascript"), ("/assets/app.css", "text/css")):
            asset = http.get(path)
            assert asset.status_code == 200 and content_type in asset.headers["content-type"]
            assert asset.headers["cache-control"] == "no-cache"
            cached = http.get(path, headers={"If-None-Match": asset.headers["etag"]})
            assert cached.status_code == 304 and cached.headers["cache-control"] == "no-cache"
        assert http.get("/assets/%2e%2e/app.py").status_code == 404
        assert http.get("/assets/missing.js").status_code == 404
        assert http.get("/readyz").status_code == 200 and calls == []


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": " \n\t "}, {"query": "x" * 2001},
    {"query": 123}, {"query": None}, {"query": "Film", "question": " "},
    {"query": "Film", "question": "x" * 2001}, {"query": "Film", "top_k": 30}])
def test_validation_rejects_before_inference(retrieval, body):
    service, calls, _ = retrieval
    with TestClient(create_app(service_factory=lambda: service)) as http:
        assert http.post("/v1/retrieve", json=body).status_code == 422
        assert calls == []


def test_source_errors_and_outage_do_not_return_cached_results(retrieval):
    service, calls, _ = retrieval
    with TestClient(create_app(service_factory=lambda: service)) as http:
        assert http.get("/v1/sources/not-a-uuid").status_code == 422
        assert http.get(f"/v1/sources/{uuid.uuid4()}").status_code == 404
        assert http.post("/v1/retrieve", json={"query": "Film"}).status_code == 200
        service.dense.client.delete("fixture", models.PointIdsList(points=[point_id("Ada")]), wait=True)
        assert http.get("/healthz").status_code == 200
        assert http.get("/readyz").status_code == 503
        response = http.post("/v1/retrieve", json={"query": "Film"})
        assert response.status_code == 503 and "passages" not in response.json()
        assert calls == ["Film"]
        assert http.get(f"/v1/sources/{point_id('Ada')}").status_code == 503


def test_overlap_is_rejected_and_caches_are_cleared(retrieval):
    service, _, _ = retrieval
    entered, release = threading.Event(), threading.Event()
    original = service.env.dense_search_fn

    def waiting(query, k):
        entered.set()
        assert release.wait(5)
        return original(query, k)

    service.env.dense_search_fn = waiting
    with TestClient(create_app(service_factory=lambda: service)) as http:
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(http.post, "/v1/retrieve", json={"query": "Film"})
            try:
                assert entered.wait(5)
                rejected = http.post("/v1/retrieve", json={"query": "Ada"})
                assert rejected.status_code == 429 and rejected.headers["retry-after"] == "1"
                assert http.get("/healthz").status_code == 200
                assert http.get("/readyz").status_code == 200
            finally:
                release.set()
            assert running.result(timeout=5).status_code == 200
        assert not any((service.env.bm25_cache, service.env.hybrid_cache, service.env.rerank_cache))
        assert http.post("/v1/retrieve", json={"query": "Ada"}).status_code == 200


def test_failed_inference_releases_lock_and_clears_caches(retrieval):
    service, _, _ = retrieval
    original = service.env.rerank_score_fn

    def fail(pairs):
        raise RuntimeError("Internal details must not be returned")

    service.env.rerank_score_fn = fail
    with TestClient(create_app(service_factory=lambda: service)) as http:
        response = http.post("/v1/retrieve", json={"query": "Film"})
        assert response.status_code == 503
        assert "Internal details" not in response.text
        assert not any((service.env.bm25_cache, service.env.hybrid_cache, service.env.rerank_cache))
        service.env.rerank_score_fn = original
        assert http.post("/v1/retrieve", json={"query": "Film"}).status_code == 200


def test_json_body_limit_and_missing_startup(retrieval):
    service, calls, _ = retrieval
    with TestClient(create_app(service_factory=lambda: service)) as http:
        assert http.post("/v1/retrieve", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413
        assert calls == []
        assert http.post("/v1/retrieve", content=b"{").status_code == 422
        assert http.post("/v1/answer", json={"question": "Film?"}).status_code == 503
    # Without a lifespan, readiness fails explicitly rather than loading models per request.
    no_start = TestClient(create_app(service_factory=lambda: service))
    assert no_start.get("/readyz").status_code == 503


def test_chunked_body_limit_before_app_runs():
    import asyncio

    reached = []

    async def downstream(scope, receive, send):
        reached.append(1)

    async def exercise():
        chunks = deque([{"type": "http.request", "body": b"a" * 8, "more_body": True},
                        {"type": "http.request", "body": b"b" * 8, "more_body": False}])
        output = []

        async def receive():
            return chunks.popleft()

        async def send(message):
            output.append(message)

        await BodyLimitMiddleware(downstream, max_bytes=10)({"type": "http", "method": "POST"}, receive, send)
        assert output[0]["status"] == 413 and reached == []

    asyncio.run(exercise())


def test_startup_failure_does_not_report_ready():
    def fail():
        raise ValueError("Corpus fingerprint mismatch")

    with pytest.raises(ValueError, match="fingerprint"):
        with TestClient(create_app(service_factory=fail)):
            pass


def test_shared_loader_checks_config_before_loading_models(retrieval, tmp_path, monkeypatch):
    import yaml
    import posttrain.retrieve.service as module
    from posttrain.retrieve.embedding import EmbeddingRecipe

    service, _, _ = retrieval
    docs, corpus = service.dense.index.docs, service.env.corpus
    recipe = EmbeddingRecipe("bge", "a" * 40, "qwen", "b" * 40).to_dict()
    manifest = {**service.dense.index.manifest, "source_corpus_sha256": corpus_digest(corpus), "embedding_recipe": recipe}
    write_json(tmp_path / "snapshot/corpus.json", corpus)
    write_json(tmp_path / "snapshot/manifest.json", {"corpus_sha256": corpus_digest(corpus), "baseline_kind": "fixture"})
    config = {"snapshot_dir": "snapshot", "index_dir": "index", "embedding": {**recipe, "device": "cuda:0"},
              "reranker": {"model_id": "ranker", "revision": "c" * 40, "batch_size": 8},
              "qdrant": {"url": "http://127.0.0.1:6333"}}
    path = tmp_path / "config.yaml"
    calls = []

    def dense_factory(cfg, cropped, *, corpus):
        calls.append(cfg)
        assert cfg["qdrant"]["index_dir"] == str(tmp_path / "index")
        return service.dense

    monkeypatch.setattr(module, "load_artifact", lambda root: (manifest, docs))
    monkeypatch.setattr(module, "build_dense_retriever", dense_factory)
    monkeypatch.setattr(module, "CrossEncoderReranker", lambda **kwargs:
                        SimpleNamespace(score=service.reranker.score, loading_info={}))
    config["embedding"]["query_prefix"] = "changed"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding recipe"):
        module.load_retrieval_service(path, project_root=tmp_path)
    assert calls == []
    config["embedding"] = {**recipe, "device": "cuda:0"}
    config["reranker"]["revision"] = "main"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="full commit"):
        module.load_retrieval_service(path, project_root=tmp_path)
    assert calls == []
    config["reranker"]["revision"] = "c" * 40
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = module.load_retrieval_service(path, project_root=tmp_path)
    assert len(calls) == 1 and loaded.describe()["baseline_kind"] == "fixture"
    loaded.close()

"""Exercise full-index API contracts without loading the GPU models or the full corpus."""
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from posttrain.api.app import create_app
from posttrain.retrieve.beir_service import BeirIndex, BeirRetrievalService
from posttrain.retrieve.qdrant import point_id
from posttrain.retrieve.service import RetrievalUnavailable
from posttrain.retrieve.snapshot import digest
from test_generation_service import scripted_generation


@pytest.fixture
def full_service():
    index = object.__new__(BeirIndex)
    index.client = QdrantClient(":memory:")
    index.name = "test_full"
    docs = [{"title": t, "text": text} for t, text in (
        ("Film", "Directed by Ada."), ("Ada", "Born in 1970."), ("River", "Water."))]
    index.run = {"dimension": 2, "count": 3, "shard_size": 3}
    index.order = {d["title"]: i for i, d in enumerate(docs)}
    index.fingerprint = digest(docs)
    index.client.create_collection(index.name, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
        metadata={"run": digest(index.run), "catalog": index.fingerprint, "ready": True})
    index.client.upsert(index.name, points=[
        models.PointStruct(id=point_id(d["title"]), vector=[1., 0.], payload={**d, "corpus_order": i})
        for i, d in enumerate(docs)])
    model = {"model_id": "fixture", "revision": "a" * 40}
    index.cfg = {"embedding": model}
    index.identity = {"document_count": 3, "reranker": model, "bm25_candidates": 60, "dense_candidates": 60,
                      "rrf_constant": 60, "rerank_candidates": 20, "passages_returned": 3, "dense_mode": "exact"}
    index.shard = lambda start: (docs, None)
    index.encode = lambda query: query
    index.dense = lambda query: (list(index.order), [], 0)
    calls = []

    def score(pairs):
        calls.append(pairs[0][0])
        return [0.0] * len(pairs), None

    index.bm25 = SimpleNamespace(search=lambda query, k: [(t, 1) for t in reversed(index.order)])
    index.reranker = SimpleNamespace(score=score, batch_size=8)
    service = BeirRetrievalService(index)
    try:
        yield service, index, calls
    finally:
        service.close()


def test_length_grouping_only_changes_initial_batches(full_service):
    original, index, _ = full_service
    batches = []

    def score(pairs):
        batches.append([p[1].split()[0] for p in pairs])
        return [1.0] * len(pairs), {}

    index.reranker.score = score
    index.identity["group_initial_by_length"] = True
    grouped = BeirRetrievalService(index)
    assert grouped._info["pipeline_fingerprint"] != original._info["pipeline_fingerprint"]
    assert grouped._info["retrieval"]["group_initial_by_length"]
    for initial in (True, False):
        docs = index.retrieve_hybrid_rerank("Film", "Ada", initial=initial)
        assert [doc["title"] for doc in docs] == list(index.order)
    assert batches == [["River", "Ada", "Film"], list(index.order)]


def test_close_grouped_scores_rescore_only_initial_queries(full_service, monkeypatch):
    from pathlib import Path
    from posttrain.retrieve import beir_service

    baseline, index, _ = full_service
    batches = []

    def score(pairs):
        batches.append([p[1].split()[0] for p in pairs])
        return [1., 1., 1.], {}

    index.reranker.score = score
    monkeypatch.setattr(beir_service, "QdrantClient", lambda **kwargs: index.client)
    monkeypatch.setattr(beir_service, "BeirIndex", lambda root, client: index)
    service = beir_service.load_beir_service(Path(__file__).resolve().parents[1], group_initial_by_length=True)
    batches.clear()
    assert service.describe()["pipeline_fingerprint"] != baseline.describe()["pipeline_fingerprint"]
    assert service.describe()["retrieval"]["grouping_gap"] == 0.1
    assert service.describe()["retrieval"]["selective_fallback"] is True
    assert "selective_fallback" not in baseline.describe()["retrieval"]
    service.retrieve("Film")
    service.retrieve("Ada", question="Film")
    assert batches == [["River", "Ada", "Film"], list(index.order), list(index.order)]


def test_full_index_search_followup_and_source(full_service):
    service, index, calls = full_service
    with TestClient(create_app(service_factory=lambda: service)) as http:
        info = http.get("/v1/corpus").json()
        assert info["baseline_kind"] == "beir_hotpot_v1" and not info["answer_generation"]
        assert info["retrieval"]["rerank_candidates"] == 20 and info["retrieval"]["passages_returned"] == 3
        for body in ({"query": "Film"}, {"query": "Ada", "question": "Film"}):
            result = http.post("/v1/retrieve", json=body).json()
            assert result["index_fingerprint"] == info["index_fingerprint"] == index.fingerprint
            assert result["pipeline_fingerprint"] == info["pipeline_fingerprint"]
            assert [p["rank"] for p in result["passages"]] == [1, 2, 3]
            for passage in result["passages"]:
                assert http.get(passage["source_url"]).json()["source"] == {
                    k: v for k, v in passage.items() if k != "rank"}
        assert calls == ["Film", "Film\nSearch query: Ada"]
        assert http.get("/v1/sources/" + point_id("Unknown")).status_code == 404
        with service.inference_session():
            assert http.post("/v1/retrieve", json={"query": "Ada"}).status_code == 429
    with pytest.raises(RetrievalUnavailable):
        service.ready()


@pytest.mark.parametrize("initial", [True, False])
def test_full_index_overlaps_searches_and_preserves_order(full_service, initial):
    _, index, _ = full_service
    query = "Film" if initial else "Ada"
    terms = None if initial else "Ada\nFilm"
    expected = index.hybrid("Film", query, list(index.order), initial=initial, lexical_query=terms)
    caller = threading.current_thread()
    started, encoded = threading.Event(), threading.Event()
    search = index.bm25.search

    def lexical(text, k):
        assert threading.current_thread() is not caller
        assert (text, k) == (terms or query, 100)
        started.set()
        assert encoded.wait(5)
        return search(text, k)

    def encode(text):
        assert threading.current_thread() is caller
        assert text == query and started.wait(5)
        encoded.set()
        return text

    index.bm25.search = lexical
    index.encode = encode
    assert index.hybrid("Film", query, initial=initial, lexical_query=terms) == expected
    assert expected["bm25"] == expected["pool"] == list(index.order)


@pytest.mark.parametrize("failure", ["bm25", "encode", "dense"])
def test_full_index_search_failure_joins_worker_before_retry(full_service, failure):
    service, index, calls = full_service
    search, encode, dense = index.bm25.search, index.encode, index.dense
    workers = []
    started = threading.Event()

    def fail(*args):
        assert started.wait(5)
        raise ValueError(failure)

    def lexical(text, k):
        workers.append(threading.current_thread())
        started.set()
        return fail() if failure == "bm25" else search(text, k)

    index.bm25.search = lexical
    if failure != "bm25":
        setattr(index, failure, fail)
    with pytest.raises(RetrievalUnavailable) as exc:
        service.retrieve("Film")
    assert str(exc.value.__cause__) == failure
    assert not workers[0].is_alive() and not calls
    index.bm25.search, index.encode, index.dense = search, encode, dense
    assert service.retrieve("Film")["passages"][0]["title"] == "Film"


@pytest.mark.parametrize("change", [{"text": "Edited"}, {"title": "River"}, {"corpus_order": 1}])
def test_full_index_rejects_altered_sources(full_service, change):
    service, index, _ = full_service
    pid = point_id("Film")
    with TestClient(create_app(service_factory=lambda: service)) as http:
        index.client.set_payload(index.name, payload=change, points=[pid])
        assert http.get("/v1/sources/" + pid).status_code == 503
        assert http.post("/v1/retrieve", json={"query": "Film"}).status_code == 503
        index.client.delete(index.name, points_selector=[pid])
        assert http.get("/readyz").status_code == 503


def test_full_index_supports_existing_gated_policy(full_service):
    service, _, calls = full_service
    generation, model = scripted_generation(service)
    result = generation.answer("Film birth year?")
    assert result["answer"] == "1970" and model.enabled
    assert calls == ["Film birth year?", "Film birth year?\nSearch query: Ada"]


def test_answer_link_is_separate_from_model_evidence(full_service):
    service, index, _ = full_service
    generation, _ = scripted_generation(service)
    packet = generation.answer("Film birth year?")
    saved = {**packet, "answer": "Ada", "passages": packet["passages"][:1]}
    replay = SimpleNamespace(answer=lambda question: saved, close=lambda: None)
    with TestClient(create_app(service_factory=lambda: service, generation_factory=lambda _: replay)) as http:
        body = {"question": saved["question"]}
        result = http.post("/v1/answer", json=body).json()
        link = result.pop("related_article")
        assert result == saved
        pid = point_id("Ada")
        assert link == {"source_id": pid, "title": "Ada", "source_url": "/v1/sources/" + pid}
        assert http.get(link["source_url"]).json()["source"] == {**link, "text": "Born in 1970."}
        saved["passages"] = packet["passages"]
        assert http.post("/v1/answer", json=body).json() == saved
        index.client.set_payload(index.name, payload={"text": "Edited"}, points=[pid])
        assert http.get(link["source_url"]).status_code == 503

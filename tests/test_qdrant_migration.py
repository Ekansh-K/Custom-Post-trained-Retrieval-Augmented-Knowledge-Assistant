from __future__ import annotations

import copy
from contextlib import closing
import json

import numpy as np
import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from posttrain.data.hotpot_migration import reconstruct
from posttrain.retrieve.embedding import EmbeddingRecipe
from posttrain.retrieve.qdrant import QdrantIndex, checked_vectors, point_id
from posttrain.retrieve.snapshot import corpus_digest, digest, file_digest, write_json
from posttrain.rl.env_upgrade import HybridRerankEnvironment, crop_corpus_passages, rollout_upgraded
from posttrain.rl.upgraded_eval_runner import build_dense_retriever
from tests.test_env_upgrade import DummyTokenizer


def fixture_data():
    docs = [{"title": t, "text": text} for t, text in (
        ("Film", "The film director is Ada."), ("Ada", "Ada was born in 1970."),
        ("River", "A river flows downstream."))]
    vectors = np.array([[1, 0, 0], [.8, .6, 0], [0, 0, 1]], dtype=np.float32)
    manifest = {"count": 3, "dimension": 3, "cropped_corpus_sha256": corpus_digest(docs),
                "index_fingerprint": digest([docs, vectors.tolist()])}
    return docs, vectors, manifest


def test_persist_resume_and_exact_scores(tmp_path):
    docs, vectors, manifest = fixture_data()
    client = QdrantClient(path=str(tmp_path / "db"))
    index = QdrantIndex(client, "test", manifest, docs)
    first = index.import_vectors(vectors, batch_size=2)
    assert first["written"] == 3
    assert index.import_vectors(vectors)["verified_existing"] == 3
    assert index.fetch(["Ada", "Film"]) == [docs[1], docs[0]]
    query = np.array([1, .5, 0], dtype=np.float32)
    hits = index.search_vector(query, 3, exact=True)
    expected = vectors @ query
    assert [t for t, _ in hits] == [docs[i]["title"] for i in np.argsort(-expected)]
    np.testing.assert_allclose([s for _, s in hits], np.sort(expected)[::-1], atol=2e-6)
    client.close()
    reopened = QdrantClient(path=str(tmp_path / "db"))
    try:
        again = QdrantIndex(reopened, "test", manifest, docs)
        again.check_collection()
        assert again.search_vector(query, 3, exact=True) == hits
    finally:
        reopened.close()


def test_interrupted_import_resumes_from_remote_points(tmp_path, monkeypatch):
    docs, vectors, manifest = fixture_data()
    client = QdrantClient(path=str(tmp_path / "db"))
    try:
        index = QdrantIndex(client, "test", manifest, docs)
        original = client.upsert
        calls = []

        def fail_second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("Interrupted")
            return original(*args, **kwargs)

        monkeypatch.setattr(client, "upsert", fail_second)
        with pytest.raises(RuntimeError, match="Interrupted"):
            index.import_vectors(vectors, batch_size=2)
        with pytest.raises(ValueError, match="incomplete"):
            index.check_collection()
        with pytest.raises(ValueError, match="incomplete"):
            index.search_vector([1, 0, 0], 1)
        monkeypatch.setattr(client, "upsert", original)
        report = index.import_vectors(vectors, batch_size=2)
        assert report["verified_existing"] == 2
        assert report["written"] == 1
        index.check_collection()
    finally:
        client.close()


def test_schema_corruption_and_missing_ids(tmp_path):
    docs, vectors, manifest = fixture_data()
    with closing(QdrantClient(path=str(tmp_path / "db"))) as client:
        index = QdrantIndex(client, "test", manifest, docs)
        index.import_vectors(vectors)
        wrong = QdrantIndex(client, "test", {**manifest, "index_fingerprint": "different"}, docs)
        with pytest.raises(ValueError, match="different corpus"):
            wrong.import_vectors(vectors)
        client.set_payload("test", {"text": "corrupted"}, points=[point_id("Ada")])
        with pytest.raises(ValueError, match="passage mismatch"):
            index.fetch(["Ada"])
        assert index.import_vectors(vectors)["written"] == 1
        client.delete("test", points_selector=models.PointIdsList(points=[point_id("Ada")]), wait=True)
        with pytest.raises(KeyError, match="Missing source"):
            index.fetch(["Ada"])
        with pytest.raises(ValueError, match="point count"):
            index.check_collection()
        assert index.import_vectors(vectors)["written"] == 1
        # An alien generation cannot enter search results or become a ready collection.
        client.upsert("test", [models.PointStruct(id=point_id("alien"), vector=[10., 0., 0.],
                         payload={"index_fingerprint": "alien"})], wait=True)
        assert "alien" not in [t for t, _ in index.search_vector([1, 0, 0], 3, exact=True)]
        with pytest.raises(ValueError, match="unexpected point IDs"):
            index.import_vectors(vectors)
        with pytest.raises(ValueError, match="incomplete"):
            index.check_collection()


@pytest.mark.parametrize("values", [np.zeros((3, 3)), np.full((3, 3), np.nan),
                                   np.ones((3, 2)), np.ones((2, 3)), np.ones(3)])
def test_invalid_vectors_are_rejected_before_write(values):
    with pytest.raises(ValueError):
        checked_vectors(values, rows=3, dimension=3)


def test_transient_write_retry_and_query_failure(tmp_path, monkeypatch):
    import posttrain.retrieve.qdrant as qdrant_module

    docs, vectors, manifest = fixture_data()
    with closing(QdrantClient(path=str(tmp_path / "db"))) as client:
        index = QdrantIndex(client, "test", manifest, docs)
        original, attempts = client.upsert, []

        def transient(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise ResponseHandlingException(TimeoutError("temporary"))
            return original(*args, **kwargs)

        monkeypatch.setattr(client, "upsert", transient)
        monkeypatch.setattr(qdrant_module.time, "sleep", lambda _: None)
        assert index.import_vectors(vectors)["written"] == 3
        assert len(attempts) == 2 and client.count("test").count == 3

        def unavailable(*args, **kwargs):
            raise ResponseHandlingException(ConnectionError("unavailable"))

        monkeypatch.setattr(client, "query_points", unavailable)
        with pytest.raises(ResponseHandlingException):
            index.search_vector([1, 0, 0], 1)


def test_titles_cannot_silently_overwrite():
    docs, _, _ = fixture_data()
    with pytest.raises(ValueError, match="unique"):
        QdrantIndex(None, "test", {}, [docs[0], docs[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        crop_corpus_passages([docs[0], docs[0]], DummyTokenizer(), 256)


def raw_example(i, titles=("Film", "Ada"), sentences=None):
    return {"id": str(i), "question": f"Question {i}", "answer": "1970", "type": "bridge", "level": "easy",
            "context": {"title": list(titles), "sentences": sentences or [["Director Ada."], ["Born 1970."]]},
            "supporting_facts": {"title": list(titles), "sent_id": [0, 0]}}


def test_reconstruction_is_deterministic_and_preserves_support():
    rows = [raw_example("reserved"), raw_example(1), raw_example(2, sentences=[["Conflicting film."], ["Born 1970."]]),
            raw_example(3, ("River", "Lake")), raw_example(4, ("Extra", "Other"))]
    before = copy.deepcopy(rows)
    a = reconstruct(lambda: iter(rows), corpus_size=5, dev_size=2, excluded_ids=["reserved"])
    b = reconstruct(lambda: iter(rows), corpus_size=5, dev_size=2, excluded_ids=["reserved"])
    assert a == b and rows == before
    assert [r["id"] for r in a["dev"]] == ["1", "3"]
    assert a["manifest"]["skipped_dev_context_conflicts"] == 1
    assert not a["manifest"]["historical_baseline_reproduced"]
    corpus = {d["title"]: d["text"] for d in a["corpus"]}
    for ex in a["dev"]:
        for p in ex["paragraphs"]:
            assert p["text"] == corpus[p["title"]]
    with pytest.raises(ValueError, match="cannot hold"):
        reconstruct(lambda: iter(rows), corpus_size=1, dev_size=1)


def test_embedding_recipe_must_be_pinned():
    with pytest.raises(ValueError, match="full commit"):
        EmbeddingRecipe("bge", "main", "qwen", "main")


def test_backend_rejects_unknown_setting():
    with pytest.raises(ValueError, match="Unknown dense backend"):
        build_dense_retriever({"dense_backend": "typo"}, [])


def test_backend_factory_binds_recipe_corpus_and_online_queries(tmp_path, monkeypatch):
    import posttrain.retrieve.embedding as embedding_module
    import posttrain.retrieve.qdrant as qdrant_module
    import posttrain.rl.upgraded_eval_runner as runner

    docs, vectors, _ = fixture_data()
    corpus = [{**d, "doc_id": d["title"]} for d in docs]
    recipe = EmbeddingRecipe("bge", "a" * 40, "qwen", "b" * 40).to_dict()
    np.save(tmp_path / "vectors.npy", vectors)
    identity = {"count": len(docs), "dimension": 3, "embedding_recipe": recipe,
                "collection": "test", "source_corpus_sha256": corpus_digest(corpus),
                "cropped_corpus_sha256": corpus_digest(docs), "vectors_sha256": file_digest(tmp_path / "vectors.npy")}
    manifest = {**identity, "index_fingerprint": digest(identity)}
    write_json(tmp_path / "artifact.json", manifest)
    write_json(tmp_path / "documents.json", docs)

    class Encoder:
        def __init__(self, supplied_recipe, **kwargs):
            assert supplied_recipe.to_dict() == recipe

        def query(self, query):
            return np.array([0, 1, 0] if query == "Ada" else [1, 0, 0], dtype=np.float32)

    cfg = {"dense_backend": "qdrant", "dense_model_id": "bge", "passage_tokens": 256,
           "model": {"model_id": "qwen", "revision": "b" * 40},
           "qdrant": {"index_dir": str(tmp_path), "exact": True}}
    with closing(QdrantClient(path=str(tmp_path / "db"))) as client:
        QdrantIndex(client, "test", manifest, docs).import_vectors(vectors)
        monkeypatch.setattr(qdrant_module, "QdrantClient", lambda **kwargs: client)
        monkeypatch.setattr(embedding_module, "BgeEncoder", Encoder)
        dense = build_dense_retriever(cfg, docs, corpus=corpus)
        assert dense.search("Film", 1) == ["Film"]
        assert dense.search("Ada", 1) == ["Ada"]
        with pytest.raises(ValueError, match="BM25 source"):
            build_dense_retriever(cfg, docs, corpus=[{**d, "text": "changed"} for d in corpus])
        with pytest.raises(ValueError, match="embedding recipe"):
            build_dense_retriever({**cfg, "dense_model_id": "other"}, docs, corpus=corpus)
        with pytest.raises(ValueError, match="Runtime passages"):
            build_dense_retriever(cfg, [{**d, "text": "changed"} for d in docs], corpus=corpus)
    monkeypatch.setattr(runner, "DenseRetriever", lambda *args, **kwargs: "legacy")
    assert build_dense_retriever({"dense_model_id": "bge", "passage_tokens": 256}, docs) == "legacy"


def test_qdrant_initial_and_followup_use_correct_sources(tmp_path):
    docs, vectors, manifest = fixture_data()
    corpus = [{**d, "doc_id": d["title"]} for d in docs]
    with closing(QdrantClient(path=str(tmp_path / "db"))) as client:
        index = QdrantIndex(client, "test", manifest, docs)
        index.import_vectors(vectors)
        calls = []

        def dense(query, k):
            calls.append(query)
            v = [0, 1, 0] if query == "Ada" else [1, 0, 0]
            return [t for t, _ in index.search_vector(v, k, exact=True)]

        def rerank(pairs):
            return [float("Ada" in p[1]) for p in pairs], {}

        env = HybridRerankEnvironment(corpus, {d["title"]: d for d in docs}, k=2,
                                      dense_search_fn=dense, rerank_score_fn=rerank)
        initial = env.retrieve_hybrid_rerank("Film director birth year?", "Film", initial=True)
        tok = DummyTokenizer()
        scripted = iter(["<search>Ada</search>", "<answer>1970</answer>"])

        def turn(*args, **kwargs):
            text = next(scripted)
            return tok.encode(text), text, "tag"

        traj, obs = rollout_upgraded(None, tok, "Film director birth year?", initial,
            lambda q: env.retrieve_hybrid_rerank("Film director birth year?", q), turn_fn=turn)
        assert calls == ["Film", "Ada"] and traj.final_answer == "1970"
        assert obs and all(p == docs[[d["title"] for d in docs].index(p["title"])] for p in initial)
        assert index.fetch([p["title"] for p in initial]) == initial

from contextlib import closing
import sys

import numpy as np
from qdrant_client import QdrantClient
import yaml

from scripts import import_local_qdrant as script
from posttrain.retrieve.embedding import EmbeddingRecipe
from posttrain.retrieve.qdrant import QdrantDenseRetriever, QdrantIndex
from posttrain.retrieve.snapshot import corpus_digest, digest, file_digest, write_json


def test_notebook_import_persists_reopens_and_supports_local_dense_queries(tmp_path, monkeypatch):
    docs = [{"title": "Film", "text": "The director is Ada."}, {"title": "Ada", "text": "Ada was born in 1970."}]
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    np.save(index_dir / "vectors.npy", vectors, allow_pickle=False)
    recipe = EmbeddingRecipe("bge-fixture", "a" * 40, "qwen-fixture", "b" * 40).to_dict()
    identity = {"count": 2, "dimension": 2, "collection": "fixture", "cropped_corpus_sha256": corpus_digest(docs),
                "vectors_sha256": file_digest(index_dir / "vectors.npy"), "embedding_recipe": recipe}
    manifest = {**identity, "index_fingerprint": digest(identity)}
    write_json(index_dir / "artifact.json", manifest)
    write_json(index_dir / "documents.json", docs)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"index_dir": "index", "qdrant": {"path": "db", "exact": True}}))
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["import_local_qdrant.py", "--config", str(config)])
    script.main()
    script.main()
    with closing(QdrantClient(path=str(tmp_path / "db"))) as client:
        index = QdrantIndex(client, "fixture", manifest, docs)
        index.check_collection()
        assert index.fetch(["Ada"]) == [docs[1]]

    class Encoder:
        def __init__(self, *args, **kwargs):
            pass

        def query(self, query):
            return np.array([1, 0], dtype=np.float32)

    monkeypatch.setattr("posttrain.retrieve.embedding.BgeEncoder", Encoder)
    dense = QdrantDenseRetriever({"index_dir": str(index_dir), "path": str(tmp_path / "db"), "exact": True}, docs)
    try:
        assert dense.search("Film", 2) == ["Film", "Ada"]
    finally:
        dense.client.close()

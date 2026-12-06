from pathlib import Path

import numpy as np

from posttrain.data.corpus import load_jsonl, save_jsonl
from posttrain.retrieve.index import IndexBundle


def test_save_load_jsonl_roundtrip(tmp_path: Path):
    rows = [
        {"doc_id": "Ada", "title": "Ada", "text": "wrote notes"},
        {"doc_id": "Bob", "title": "Bob", "text": "built things"},
    ]
    path = tmp_path / "corpus.jsonl"
    save_jsonl(path, rows)
    assert load_jsonl(path) == rows


def test_index_bundle_roundtrip_without_embedder(tmp_path: Path):
    corpus = [
        {"doc_id": "Ada", "title": "Ada", "text": "wrote notes"},
        {"doc_id": "Bob", "title": "Bob", "text": "built things"},
    ]
    bm25 = IndexBundle.build_bm25(corpus)
    embeddings = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    bundle = IndexBundle(
        doc_ids=[d["doc_id"] for d in corpus],
        bm25=bm25,
        embeddings=embeddings,
        meta={"embedder": "fake"},
    )
    out = tmp_path / "hotpot"
    bundle.save(out)

    loaded = IndexBundle.load(out)
    assert loaded.doc_ids == ["Ada", "Bob"]
    assert loaded.dense_embeddings_path == out / "embeddings.npy"
    assert loaded.bm25_dir == out / "bm25"
    assert loaded.embeddings is not None
    assert loaded.embeddings.shape == (2, 3)
    assert loaded.meta["n_docs"] == 2

    from posttrain.retrieve.bm25 import tokenize

    results = loaded.bm25.retrieve([tokenize("Ada wrote")], k=1, show_progress=False)
    assert str(results.documents[0][0]) == "Ada"

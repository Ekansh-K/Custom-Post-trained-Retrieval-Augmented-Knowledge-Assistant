import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from posttrain.retrieve.beir_bm25 import DiskBM25, build_bm25
from posttrain.retrieve.beir_export import export_shards
from posttrain.retrieve.beir_qdrant import BulkPoints, read_shard, verify_catalog
from posttrain.retrieve.bm25 import Bm25Index, tokenize
from posttrain.retrieve.snapshot import file_digest


@pytest.fixture
def fixture(tmp_path):
    rows = [{"doc_id": title, "title": title, "text": body} for title, body in [
        ("Ann", "First singer and composer, rock band."),
        ("Ben", "Composer composer, rock!"), ("Café", "Singer and dancer"),
        ("River", "A tributary in Montana"), ("Guitar", "rock band singer")]]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    meta = {"n_documents": len(rows), "corpus_sha256": file_digest(corpus), "fingerprint": "fixture"}
    return rows, corpus, meta, tmp_path / "index"


def test_disk_bm25_matches_original_scores_and_ranking(fixture):
    rows, corpus, meta, root = fixture
    info = build_bm25(corpus, meta, root / "bm25")
    assert build_bm25(corpus, meta, root / "bm25") == info
    disk = DiskBM25(root / "bm25", meta)
    original = Bm25Index(rows)
    for q in ("rock band", "singer and composer", "composer composer", "montana", "absent", "café"):
        np.testing.assert_array_equal(disk.model.get_scores(tokenize(q)), original._retriever.get_scores(tokenize(q)))
        assert disk.search(q, 3) == original.search(q, 3)
    del disk
    (root / "bm25/titles.jsonl").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        DiskBM25(root / "bm25", meta)


def test_integrity_before_import(fixture):
    rows, corpus, meta, root = fixture
    build_bm25(corpus, meta, root / "bm25")
    export_shards(corpus, meta, root, {}, lambda records: (records, np.ones((len(records), 384))), shard_size=2)
    run = json.loads((root / "run.json").read_bytes())
    fingerprints = [read_shard(root, run, start)[0] for start in [0, 2, 4]]
    assert verify_catalog(root, run, fingerprints)
    with pytest.raises(ValueError, match="differ"):
        verify_catalog(root, run, fingerprints[::-1])
    (root / "00000002/vectors.npy").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Invalid dense shard"):
        read_shard(root, run, 2)


def test_shard_reader_verifies_each_file_once_and_detects_later_edits(fixture, monkeypatch):
    rows, corpus, meta, root = fixture
    export_shards(corpus, meta, root, {}, lambda docs: (docs, np.ones((len(docs), 384))), shard_size=2)
    run = json.loads((root / "run.json").read_bytes())
    path = root / "00000002"
    opens = []
    original_open = Path.open

    def track_open(file, *args, **kwargs):
        if file.parent == path:
            opens.append(file.name)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    _, docs, vectors = read_shard(root, run, 2)
    assert sorted(opens) == ["documents.json", "manifest.json", "vectors.npy"]
    assert docs == rows[2:4] and docs[0]["title"] == "Café"
    np.testing.assert_array_equal(vectors, np.ones((2, 384), dtype=np.float32))
    original = (path / "documents.json").read_bytes()
    (path / "documents.json").write_bytes(original.replace(b"Singer", b"Author"))
    with pytest.raises(ValueError, match="Invalid dense shard"):
        read_shard(root, run, 2)
    (path / "documents.json").write_bytes(original)
    np.save(path / "vectors.npy", np.full((2, 384), 2.0))
    with pytest.raises(ValueError, match="Invalid dense shard"):
        read_shard(root, run, 2)


def test_resume_verifies_vectors_and_protects_ready_collection(fixture):
    docs = fixture[0][:2]
    vectors = np.eye(2, dtype=np.float32)
    stored = []

    def handle(request):
        if request.method == "PUT":
            batch = json.loads(request.content)["batch"]
            stored[:] = [{"id": i, "payload": p, "vector": v} for i, p, v in
                         zip(batch["ids"], batch["payloads"], batch["vectors"])]
            return httpx.Response(200, json={"result": {"status": "completed"}})
        return httpx.Response(200, json={"result": stored[::-1]})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handle)) as http:
        points = BulkPoints(http, "test")
        assert points.sync(8, docs, vectors, existing=False, read_only=False) == 2
        assert stored[1]["payload"]["corpus_order"] == 9
        assert points.sync(8, docs, vectors, existing=True, read_only=False) == 0
        stored[0]["vector"][0] = 0
        with pytest.raises(ValueError, match="readback"):
            points.sync(8, docs, vectors, existing=True, read_only=True)
        assert points.sync(8, docs, vectors, existing=True, read_only=False) == 2
        stored[0]["payload"]["text"] = "changed"
        with pytest.raises(ValueError, match="readback"):
            points.sync(8, docs, vectors, existing=True, read_only=True)

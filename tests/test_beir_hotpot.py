import json

import numpy as np
import pytest

from posttrain.data import beir_hotpot as beir
from posttrain.retrieve.beir_export import export_shards
from posttrain.retrieve.snapshot import digest, file_digest, write_json


QUESTION = {"id": "q1", "paragraphs": [{"title": "Café", "sentences": ["Two words."]}],
            "supporting_facts": [{"title": "Café", "sent_id": 0}]}


def test_snapshot_round_trip_and_guards(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, dev, out = tmp_path / "raw.parquet", tmp_path / "dev.json", tmp_path / "out"
    pq.write_table(pa.table({"_id": ["12", "15", "16"], "title": ["A", "Blank", "Café"],
                             "text": ["First", "  ", "Two  words."]}), source)
    write_json(dev, [QUESTION])
    monkeypatch.setattr(beir, "SOURCE_SHA256", file_digest(source))
    monkeypatch.setattr(beir, "SOURCE_COUNT", 3)
    monkeypatch.setattr(beir, "DEV_SHA256", digest([QUESTION]))
    meta = beir.prepare(source, dev, out)
    assert meta["n_documents"] == 2
    assert meta["excluded_blank_text"] == [{"_id": "15", "title": "Blank"}]
    assert beir.prepare(source, dev, out) == meta
    corpus = out / "corpus.jsonl"
    assert [json.loads(line)["doc_id"] for line in corpus.read_bytes().splitlines()] == ["A", "Café"]
    corpus.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        beir.prepare(source, dev, out)
    assert corpus.read_bytes() == b"changed"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        beir.prepare(source, dev, out)


@pytest.mark.parametrize("rows, error", [
    ([("1", "A", "first"), ("2", "A", "second")], "duplicate"),
    ([("1", " ", "first")], "Invalid"),
    ([("1", "Café", "Two"), ("2", "B", "Two words.")], "Missing development"),
    ([("1", "Café", "")], "Missing development"),
])
def test_bad_rows_and_support(tmp_path, rows, error):
    with pytest.raises(ValueError, match=error):
        beir.export_rows(rows, [QUESTION], tmp_path / "out", len(rows))


@pytest.fixture
def shards(tmp_path):
    source = tmp_path / "input.jsonl"
    meta = beir.export_rows([(str(i), str(i), "body") for i in range(5)], [], source, 5)
    meta["fingerprint"] = digest(meta)
    out = tmp_path / "index"
    calls = []

    def encode(rows):
        calls.append([r["title"] for r in rows])
        return rows, np.ones((len(rows), 384), dtype=np.float32)

    def run(*, recipe=None, encoder=encode, limit=None):
        return export_shards(source, meta, out, recipe or {}, encoder, shard_size=2, limit=limit)

    return run, out, calls


def test_partial_export_resumes_through_short_final_shard(shards):
    run, out, calls = shards
    assert not run(limit=1)["complete"]
    assert not (out / "catalog.json").exists()
    result = run()
    assert result["complete"] and result["reused"] == 2
    assert len(json.loads((out / "catalog.json").read_bytes())["shards"]) == 3
    assert run()["reused"] == 5
    assert calls == [["0", "1"], ["2", "3"], ["4"]]
    with pytest.raises(ValueError, match="settings changed"):
        run(recipe={"passage_tokens": 128})


@pytest.mark.parametrize("file", ["documents.json", "vectors.npy", "manifest.json"])
def test_corrupt_shard_blocks_resume(shards, file):
    run, out, calls = shards
    run(limit=1)
    (out / "00000000" / file).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        run()
    assert calls == [["0", "1"]]
    assert not (out / "catalog.json").exists()


def test_interruption_preserves_verified_shard(shards):
    run, out, _ = shards
    run(limit=1)

    def interrupt(rows):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        run(encoder=interrupt)
    assert not (out / "00000002").exists()
    assert run()["reused"] == 2


@pytest.mark.parametrize("failure", ["order", "nan", "dimension"])
def test_invalid_encoder_output_is_never_published(shards, failure):
    run, out, _ = shards

    def invalid(rows):
        vectors = np.ones((len(rows), 384))
        if failure == "order":
            return rows[::-1], vectors
        if failure == "nan":
            vectors[0, 0] = np.nan
        return rows, vectors[:, :1] if failure == "dimension" else vectors

    with pytest.raises(ValueError):
        run(encoder=invalid)
    assert not (out / "00000000").exists()

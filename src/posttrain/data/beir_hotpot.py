"""Prepare the pinned BEIR corpus without rebuilding any evaluation split."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from posttrain.retrieve.snapshot import digest, file_digest, write_json

DATASET = "BeIR/hotpotqa"
REVISION = "a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b"
SHARD = "corpus/corpus-00000-of-00001.parquet"
SOURCE_SHA256 = "23975eb1ce371778a38b49a4cc0ca23998b4e1979ee31d02b3032a3e0cd5d62e"
SOURCE_COUNT = 5_233_329
DEV_SHA256 = "846b8e6e5726902938a6a11c045201cb9ce285ec33eb128b35603bab7d8a3685"


def missing_support(question, passages):
    """Check each annotated sentence against the matching title, ignoring whitespace."""
    original = {p["title"]: p["sentences"] for p in question["paragraphs"]}
    missing = []
    for fact in question["supporting_facts"]:
        title, pos = fact["title"], fact["sent_id"]
        if pos < 0 or pos >= len(original[title]):
            raise ValueError("Invalid supporting sentence index")
        sentence = " ".join(original[title][pos].split())
        if not sentence or sentence not in " ".join(passages.get(title, "").split()):
            missing.append(fact)
    return missing


def export_rows(rows, dev, output, expected_count):
    titles = set()
    excluded = []
    needed = {f["title"] for q in dev for f in q["supporting_facts"]}
    found = {}
    with output.open("xb") as stream:
        for source_id, title, text in rows:
            if not isinstance(title, str) or not title.strip() or title in titles:
                raise ValueError(f"Invalid or duplicate BEIR title: {title!r}")
            titles.add(title)
            if not isinstance(text, str):
                raise ValueError(f"Invalid BEIR text for {title!r}")
            if not text.strip():
                excluded.append({"_id": source_id, "title": title})
                continue
            if title in needed:
                found[title] = text
            doc = {"doc_id": title, "title": title, "text": text}
            stream.write((json.dumps(doc, ensure_ascii=False) + "\n").encode("utf-8"))
    if len(titles) != expected_count:
        raise ValueError("Unexpected BEIR document count")
    for q in dev:
        if missing_support(q, found):
            raise ValueError(f"Missing development evidence for {q['id']}")
    return {"n_documents": len(titles) - len(excluded), "excluded_blank_text": excluded,
            "dev_questions": len(dev), "support_titles": len(needed),
            "support_sentences": sum(len(q["supporting_facts"]) for q in dev),
            "corpus_bytes": output.stat().st_size, "corpus_sha256": file_digest(output)}


def prepare(source: Path, dev_path: Path, out: Path):
    import pyarrow.parquet as pq

    dev = json.loads(dev_path.read_bytes())
    if digest(dev) != DEV_SHA256 or file_digest(source) != SOURCE_SHA256:
        raise ValueError("BEIR source or reconstructed development checksum mismatch")
    identity = {"schema_version": 1, "corpus_source": "beir_hotpotqa", "dataset": DATASET,
                "revision": REVISION, "source_file": SHARD, "source_sha256": SOURCE_SHA256,
                "source_count": SOURCE_COUNT, "dev_sha256": DEV_SHA256}
    if out.exists():
        meta = json.loads((out / "corpus.meta.json").read_bytes())
        if (any(meta.get(k) != v for k, v in identity.items())
                or meta.get("fingerprint") != digest({k: v for k, v in meta.items() if k != "fingerprint"})
                or file_digest(out / "corpus.jsonl") != meta["corpus_sha256"]):
            raise ValueError("Existing BEIR export differs. Use a separate directory.")
        return meta

    def rows():
        with pq.ParquetFile(source) as parquet:
            for batch in parquet.iter_batches(batch_size=16384, columns=["_id", "title", "text"]):
                yield from zip(*(column.to_pylist() for column in batch.columns), strict=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "snapshot"
        staging.mkdir()
        stats = export_rows(rows(), dev, staging / "corpus.jsonl", SOURCE_COUNT)
        meta = {**identity, **stats}
        meta["fingerprint"] = digest(meta)
        write_json(staging / "corpus.meta.json", meta)
        staging.rename(out)
    return meta

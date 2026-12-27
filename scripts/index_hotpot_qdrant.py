#!/usr/bin/env python3
"""Export pinned cropped BGE embeddings, then import and verify a Qdrant collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml
from qdrant_client import QdrantClient

from posttrain.retrieve.embedding import BgeEncoder, EmbeddingRecipe
from posttrain.retrieve.qdrant import QdrantIndex, checked_vectors, load_artifact
from posttrain.retrieve.snapshot import corpus_digest, digest, file_digest, validate_docs, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    source, out = ROOT / cfg["snapshot_dir"], ROOT / cfg["index_dir"]
    corpus = json.loads((source / "corpus.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    validate_docs(corpus)
    if corpus_digest(corpus) != source_manifest["corpus_sha256"]:
        raise ValueError("Source corpus checksum mismatch")
    recipe = EmbeddingRecipe.from_config(cfg["embedding"])
    started = time.perf_counter()
    if (out / "artifact.json").exists():
        manifest, docs = load_artifact(out)
        if (manifest["source_corpus_sha256"] != source_manifest["corpus_sha256"]
                or manifest["embedding_recipe"] != recipe.to_dict()):
            raise ValueError("Existing index uses different inputs. Choose a new index_dir")
    else:
        from transformers import AutoTokenizer
        from posttrain.rl.env_upgrade import crop_corpus_passages

        tok = AutoTokenizer.from_pretrained(recipe.crop_model_id, revision=recipe.crop_revision,
                                           trust_remote_code=False)
        cropped = crop_corpus_passages(corpus, tok, recipe.passage_tokens)
        docs = [cropped[d["title"]] for d in corpus]
        print(json.dumps({"stage": "encoding", "count": len(docs)}), flush=True)
        encoder = BgeEncoder(recipe, device=cfg["embedding"]["device"], batch_size=cfg["embedding"]["batch_size"])
        vectors = checked_vectors(encoder.documents(docs), rows=len(docs))
        out.mkdir(parents=True, exist_ok=True)
        with (out / "vectors.npy.tmp").open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        (out / "vectors.npy.tmp").replace(out / "vectors.npy")
        write_json(out / "documents.json", docs)
        identity = {"schema_version": 1, "source_corpus_sha256": source_manifest["corpus_sha256"],
                    "cropped_corpus_sha256": corpus_digest(docs), "embedding_recipe": recipe.to_dict(),
                    "count": len(docs), "dimension": vectors.shape[1], "distance": "Dot",
                    "vectors_sha256": file_digest(out / "vectors.npy")}
        # The collection name is part of the identity and is stable across retries.
        identity["collection"] = cfg["qdrant"]["collection_prefix"] + "_" + digest(identity)[:16]
        manifest = {**identity, "index_fingerprint": digest(identity)}
        write_json(out / "artifact.json", manifest)
        write_json(out / "encoding_report.json", {"seconds": time.perf_counter() - started,
                   "device": cfg["embedding"]["device"], "batch_size": cfg["embedding"]["batch_size"]})
        del encoder
    if not args.export_only:
        client = QdrantClient(url=cfg["qdrant"]["url"], timeout=60)
        try:
            index = QdrantIndex(client, manifest["collection"], manifest, docs)
            settings = cfg["qdrant"]
            report = index.import_vectors(np.load(out / "vectors.npy", allow_pickle=False),
                batch_size=settings["batch_size"], hnsw_m=settings["hnsw_m"],
                ef_construct=settings["ef_construct"], full_scan_threshold=settings["full_scan_threshold"],
                progress_path=out / "import_progress.json")
            write_json(out / "import_report.json", report)
            print(json.dumps(report, indent=2))
        finally:
            client.close()
    else:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

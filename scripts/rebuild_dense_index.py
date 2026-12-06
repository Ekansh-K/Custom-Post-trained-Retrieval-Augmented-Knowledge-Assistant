#!/usr/bin/env python3
"""Re-encode corpus with the Stage 2 embedder. Reuse frozen BM25."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from posttrain.config import load_config
from posttrain.retrieve.index import DOC_IDS_NAME, EMBEDDINGS_NAME, META_NAME


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder-config", default="configs/embedder.yaml")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = load_config(args.embedder_config)

    frozen = Path(cfg["index_frozen"])
    out = Path(cfg["index_out"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(frozen / DOC_IDS_NAME, out / DOC_IDS_NAME)
    bm25_src = frozen / "bm25"
    bm25_dst = out / "bm25"
    if bm25_src.exists():
        if bm25_dst.exists():
            shutil.rmtree(bm25_dst)
        shutil.copytree(bm25_src, bm25_dst)

    sys.path.insert(0, str(ROOT / "scripts"))
    from build_index import _count_jsonl, encode_corpus_streaming

    corpus = Path(cfg["corpus"])
    n_docs = _count_jsonl(corpus)
    emb_path = out / EMBEDDINGS_NAME
    encode_corpus_streaming(
        corpus,
        n_docs,
        cfg["output_dir"],
        args.batch_size,
        args.device,
        emb_path,
    )
    meta = {
        "n_docs": n_docs,
        "embedder": cfg["output_dir"],
        "bm25_from": str(frozen),
    }
    (out / META_NAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

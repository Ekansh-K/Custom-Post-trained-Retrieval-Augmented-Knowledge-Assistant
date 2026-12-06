#!/usr/bin/env python3
"""Fit BM25 and dense embeddings for the Hotpot corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _count_jsonl(path: Path) -> int:
    meta = path.with_suffix(".meta.json")
    if meta.exists():
        with meta.open(encoding="utf-8") as f:
            data = json.load(f)
        if "n_documents" in data:
            return int(data["n_documents"])
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def fit_bm25(corpus_path: Path, show_progress: bool = True):
    import bm25s
    from tqdm import tqdm

    from posttrain.retrieve.bm25 import tokenize

    doc_ids: list[str] = []
    tokens: list[list[str]] = []
    for doc in tqdm(
        _iter_jsonl(corpus_path),
        desc="tokenize/bm25",
        unit="doc",
        disable=not show_progress,
    ):
        doc_ids.append(doc["doc_id"])
        tokens.append(tokenize(f"{doc['title']} {doc['text']}"))
    retriever = bm25s.BM25(corpus=doc_ids)
    retriever.index(tokens, show_progress=show_progress)
    del tokens
    return retriever, doc_ids


def encode_corpus_streaming(
    corpus_path: Path,
    n_docs: int,
    model_id: str,
    batch_size: int,
    device: str | None,
    out_path: Path,
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    model = SentenceTransformer(model_id, device=device)
    # Hotpot intro paragraphs are short; avoid padding work at 512.
    model.max_seq_length = 128
    dim = int(model.get_sentence_embedding_dimension())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # memmap avoids a second giant float32 copy during np.save
    mmap = np.lib.format.open_memmap(
        str(out_path),
        mode="w+",
        dtype=np.float32,
        shape=(n_docs, dim),
    )

    batch_texts: list[str] = []
    start = 0
    pbar = tqdm(total=n_docs, desc="dense-encode", unit="doc")
    for doc in _iter_jsonl(corpus_path):
        batch_texts.append(f"{doc['title']} {doc['text']}")
        if len(batch_texts) >= batch_size:
            end = start + len(batch_texts)
            raw = np.asarray(
                model.encode(
                    batch_texts,
                    batch_size=len(batch_texts),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            mmap[start:end] = _l2_normalize(raw)
            pbar.update(len(batch_texts))
            start = end
            batch_texts = []

    if batch_texts:
        end = start + len(batch_texts)
        raw = np.asarray(
            model.encode(
                batch_texts,
                batch_size=len(batch_texts),
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        mmap[start:end] = _l2_normalize(raw)
        pbar.update(len(batch_texts))
    pbar.close()
    mmap.flush()
    return mmap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "domain.hotpot.yaml"),
    )
    parser.add_argument(
        "--corpus-path",
        default=str(ROOT / "data" / "processed" / "corpus.jsonl"),
    )
    parser.add_argument(
        "--index-dir",
        default=str(ROOT / "data" / "indexes" / "hotpot"),
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--device",
        default=None,
        help="sentence-transformers device (default: auto)",
    )
    parser.add_argument(
        "--skip-dense",
        action="store_true",
        help="Fit BM25 only (debug)",
    )
    args = parser.parse_args()

    from posttrain.config import load_config
    from posttrain.retrieve.index import IndexBundle

    cfg = load_config(args.config)
    corpus_path = Path(args.corpus_path)
    index_dir = Path(args.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    n_docs = _count_jsonl(corpus_path)
    print(f"Corpus {corpus_path} n_documents={n_docs}")

    print("Fitting BM25…")
    bm25, doc_ids = fit_bm25(corpus_path, show_progress=True)
    assert len(doc_ids) == n_docs, f"doc count mismatch: {len(doc_ids)} vs {n_docs}"

    embeddings = None
    emb_path = index_dir / "embeddings.npy"
    if not args.skip_dense:
        embedder = cfg["retrieval"]["embedder"]
        print(f"Encoding dense with {embedder} batch_size={args.batch_size}…")
        embeddings = encode_corpus_streaming(
            corpus_path,
            n_docs=n_docs,
            model_id=embedder,
            batch_size=args.batch_size,
            device=args.device,
            out_path=emb_path,
        )
        try:
            import faiss

            # Add in chunks so FAISS build does not require a second full copy plan
            index = faiss.IndexFlatIP(embeddings.shape[1])
            chunk = 100_000
            for i in range(0, n_docs, chunk):
                index.add(np.asarray(embeddings[i : i + chunk], dtype=np.float32))
            faiss.write_index(index, str(index_dir / "faiss_flat_ip.index"))
            print(f"Wrote FAISS IndexFlatIP ({n_docs} x {embeddings.shape[1]})")
        except Exception as exc:  # noqa: BLE001
            print(f"FAISS write skipped: {type(exc).__name__}: {exc}")

    # embeddings already on disk as memmap; avoid rewriting via IndexBundle
    bundle = IndexBundle(
        doc_ids=doc_ids,
        bm25=bm25,
        embeddings=None if emb_path.exists() else embeddings,
        meta={
            "embedder": cfg["retrieval"]["embedder"],
            "corpus_path": str(corpus_path),
            "n_documents": n_docs,
        },
    )
    bundle.save(index_dir)
    if embeddings is not None and not (index_dir / "embeddings.npy").exists():
        np.save(index_dir / "embeddings.npy", embeddings)
    # Ensure meta records embeddings path when written by streaming encoder
    if (index_dir / "embeddings.npy").exists():
        meta_path = index_dir / "meta.json"
        with meta_path.open(encoding="utf-8") as f:
            meta = json.load(f)
        meta["dense_embeddings_path"] = "embeddings.npy"
        meta["embedder"] = cfg["retrieval"]["embedder"]
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")

    print(f"Saved IndexBundle to {index_dir}")
    print(f"  bm25_dir={index_dir / 'bm25'}")
    print(f"  dense_embeddings_path={index_dir / 'embeddings.npy'}")


if __name__ == "__main__":
    main()

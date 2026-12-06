from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from posttrain.retrieve.bm25 import tokenize

BM25_SUBDIR = "bm25"
DOC_IDS_NAME = "doc_ids.json"
EMBEDDINGS_NAME = "embeddings.npy"
META_NAME = "meta.json"


class IndexBundle:
    """Persisted BM25 state + dense embeddings under one directory."""

    def __init__(
        self,
        doc_ids: list[str],
        bm25: Any | None = None,
        embeddings: np.ndarray | None = None,
        meta: dict | None = None,
        directory: Path | None = None,
    ):
        self.doc_ids = list(doc_ids)
        self.bm25 = bm25
        self.embeddings = embeddings
        self.meta = dict(meta or {})
        self.directory = Path(directory) if directory is not None else None

    @property
    def bm25_dir(self) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / BM25_SUBDIR

    @property
    def dense_embeddings_path(self) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / EMBEDDINGS_NAME

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        doc_ids_path = directory / DOC_IDS_NAME
        with doc_ids_path.open("w", encoding="utf-8") as f:
            json.dump(self.doc_ids, f)

        bm25_dir = directory / BM25_SUBDIR
        if self.bm25 is None:
            raise ValueError("IndexBundle.save requires a fitted bm25 retriever")
        bm25_dir.mkdir(parents=True, exist_ok=True)
        self.bm25.save(str(bm25_dir), show_progress=False)

        embeddings_path = directory / EMBEDDINGS_NAME
        if self.embeddings is not None:
            np.save(embeddings_path, np.asarray(self.embeddings, dtype=np.float32))

        has_embeddings = self.embeddings is not None or embeddings_path.exists()
        meta = {
            **self.meta,
            "n_docs": len(self.doc_ids),
            "bm25_dir": BM25_SUBDIR,
            "doc_ids_path": DOC_IDS_NAME,
            "dense_embeddings_path": EMBEDDINGS_NAME if has_embeddings else None,
        }
        with (directory / META_NAME).open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        self.directory = directory
        self.meta = meta

    @classmethod
    def load(cls, directory: str | Path) -> IndexBundle:
        import bm25s

        directory = Path(directory)
        with (directory / DOC_IDS_NAME).open(encoding="utf-8") as f:
            doc_ids = json.load(f)

        meta_path = directory / META_NAME
        meta: dict = {}
        if meta_path.exists():
            with meta_path.open(encoding="utf-8") as f:
                meta = json.load(f)

        bm25 = bm25s.BM25.load(
            str(directory / BM25_SUBDIR),
            load_corpus=False,
            show_progress=False,
        )
        bm25.corpus = doc_ids

        embeddings = None
        emb_path = directory / EMBEDDINGS_NAME
        if emb_path.exists():
            embeddings = np.load(emb_path, mmap_mode="r")

        return cls(
            doc_ids=doc_ids,
            bm25=bm25,
            embeddings=embeddings,
            meta=meta,
            directory=directory,
        )

    @classmethod
    def build_bm25(
        cls,
        corpus: list[dict],
        *,
        show_progress: bool = False,
    ) -> Any:
        """Fit a bm25s retriever on title+text; corpus values are doc_ids."""
        import bm25s

        doc_ids = [doc["doc_id"] for doc in corpus]
        texts = [f"{doc['title']} {doc['text']}" for doc in corpus]
        tokens = [tokenize(text) for text in texts]
        retriever = bm25s.BM25(corpus=doc_ids)
        retriever.index(tokens, show_progress=show_progress)
        return retriever

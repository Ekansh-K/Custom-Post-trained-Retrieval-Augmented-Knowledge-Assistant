from __future__ import annotations

import re
import os

# BM25 is CPU retrieval. bm25s 0.2.x warms up JAX during import when installed.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import bm25s


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return [tok for tok in _NON_ALNUM.split(text.lower()) if tok]


class Bm25Index:
    def __init__(self, corpus: list[dict]):
        self._doc_ids = [doc["doc_id"] for doc in corpus]
        texts = [f"{doc['title']} {doc['text']}" for doc in corpus]
        tokens = [tokenize(text) for text in texts]
        self._retriever = bm25s.BM25(corpus=self._doc_ids)
        self._retriever.index(tokens, show_progress=False)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._doc_ids:
            return []
        k = min(k, len(self._doc_ids))
        query_tokens = [tokenize(query)]
        results = self._retriever.retrieve(query_tokens, k=k, show_progress=False,
                                           backend_selection="numpy")
        docs = results.documents[0]
        scores = results.scores[0]
        return [(str(doc_id), float(score)) for doc_id, score in zip(docs, scores)]

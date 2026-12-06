from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return matrix / norms


class DenseIndex:
    def __init__(
        self,
        corpus: list[dict],
        model_id: str = DEFAULT_EMBEDDER,
    ):
        self._model_id = model_id
        self._doc_ids = [doc["doc_id"] for doc in corpus]
        self._texts = [f"{doc['title']} {doc['text']}" for doc in corpus]
        self._model: Any | None = None
        self._embeddings: np.ndarray | None = None
        self._faiss_index: Any | None = None
        self._use_faiss = False

    def _ensure_built(self) -> None:
        if self._embeddings is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self._model_id)
        raw = np.asarray(
            self._model.encode(self._texts, show_progress_bar=False),
            dtype=np.float32,
        )
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        self._embeddings = _l2_normalize(raw)

        try:
            import faiss

            index = faiss.IndexFlatIP(self._embeddings.shape[1])
            index.add(self._embeddings)
            self._faiss_index = index
            self._use_faiss = True
        except ImportError:
            self._faiss_index = None
            self._use_faiss = False

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self._doc_ids:
            return []
        self._ensure_built()
        assert self._model is not None
        assert self._embeddings is not None

        k = min(k, len(self._doc_ids))
        q = np.asarray(
            self._model.encode([query], show_progress_bar=False),
            dtype=np.float32,
        )
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = _l2_normalize(q)

        if self._use_faiss and self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q, k)
            return [
                (self._doc_ids[int(i)], float(s))
                for i, s in zip(idxs[0], scores[0])
                if int(i) >= 0
            ]

        scores = (self._embeddings @ q.T).reshape(-1)
        top = np.argsort(-scores)[:k]
        return [(self._doc_ids[int(i)], float(scores[int(i)])) for i in top]

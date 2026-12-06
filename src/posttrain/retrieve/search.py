from __future__ import annotations

from typing import Any

import numpy as np

from posttrain.retrieve.bm25 import tokenize
from posttrain.retrieve.dense import _l2_normalize
from posttrain.retrieve.hybrid import rrf_fuse
from posttrain.retrieve.index import IndexBundle


def search_bm25(bundle: IndexBundle, query: str, k: int) -> list[tuple[str, float]]:
    if bundle.bm25 is None or not bundle.doc_ids:
        return []
    k = min(k, len(bundle.doc_ids))
    results = bundle.bm25.retrieve([tokenize(query)], k=k, show_progress=False,
                                    backend_selection="numpy")
    docs = results.documents[0]
    scores = results.scores[0]
    return [(str(doc_id), float(score)) for doc_id, score in zip(docs, scores)]


def search_dense(
    bundle: IndexBundle,
    query: str,
    embedder: Any,
    k: int,
) -> list[tuple[str, float]]:
    return search_dense_many(bundle, [query], embedder, k, batch_size=1)[0]


def search_dense_many(
    bundle: IndexBundle,
    queries: list[str],
    embedder: Any,
    k: int,
    batch_size: int = 16,
) -> list[list[tuple[str, float]]]:
    if bundle.embeddings is None or not bundle.doc_ids or not queries:
        return [[] for _ in queries]
    k = min(k, len(bundle.doc_ids))
    emb = bundle.embeddings
    out: list[list[tuple[str, float]]] = []
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        q = np.asarray(embedder.encode(chunk, show_progress_bar=False), dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = _l2_normalize(q)
        scores = np.asarray(emb, dtype=np.float32) @ q.T
        for col in range(q.shape[0]):
            sc = scores[:, col]
            if k >= len(sc):
                top = np.argsort(-sc)
            else:
                part = np.argpartition(-sc, k)[:k]
                top = part[np.argsort(-sc[part])]
            out.append([(bundle.doc_ids[int(i)], float(sc[int(i)])) for i in top])
    return out


def search_hybrid(
    bundle: IndexBundle,
    query: str,
    embedder: Any,
    k: int,
    rrf_k: int = 60,
    pool: int | None = None,
) -> list[tuple[str, float]]:
    pool = pool or max(k * 2, 20)
    bm25 = search_bm25(bundle, query, pool)
    dense = search_dense(bundle, query, embedder, pool)
    return rrf_fuse([bm25, dense], k=k, rrf_k=rrf_k)

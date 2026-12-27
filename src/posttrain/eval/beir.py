"""Full BEIR retrieval with bounded scoring and verified Qdrant evidence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import time

import numpy as np
from qdrant_client import QdrantClient, models
from threadpoolctl import threadpool_limits
import yaml

from posttrain.data.beir_hotpot import DEV_SHA256
from posttrain.retrieve.beir_bm25 import DiskBM25
from posttrain.retrieve.beir_qdrant import check_schema, collection_name, read_shard, verify_catalog
from posttrain.retrieve.embedding import BgeEncoder, EmbeddingRecipe
from posttrain.retrieve.qdrant import point_id
from posttrain.retrieve.snapshot import digest, file_digest
from posttrain.rl.env_upgrade import rrf_fuse
from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker


def development(root):
    source = root / "data/processed/hotpot_qdrant_v1"
    dev = json.loads((source / "dev.json").read_bytes())
    manifest = json.loads((source / "manifest.json").read_bytes())
    if digest(dev) != DEV_SHA256 or len(dev) != 256:
        raise ValueError("Unexpected development snapshot")
    for name, sha in manifest["reserved_file_sha256"].items():
        if file_digest(root / name.replace("\\", "/")) != sha:
            raise ValueError("Reserved IDs changed")
    return dev


def verified_generation(root, rerank_candidates=20, passages_returned=3):
    """Read a completed development run only if it still matches its verification record."""
    suffix = evaluation_suffix(rerank_candidates, passages_returned)
    path = root / f"artifacts/beir_generation_development{suffix}.json"
    check = json.loads((root / f"artifacts/beir_generation{suffix}_check.json").read_bytes())
    if file_digest(path) != check["report_sha256"]:
        raise ValueError("Saved answers differ from the verified development run")
    report = json.loads(path.read_bytes())
    if (not report["complete"] or report["reserved_final_test_executed"]
            or report["dev_sha256"] != DEV_SHA256):
        raise ValueError("Expected the completed development report")
    return report, check


def verified_development_runs(root):
    """Load the three comparable full-index runs in order of execution."""
    reports, records = [], []
    for width, count in ((20, 3), (40, 3), (40, 5)):
        report, check = verified_generation(root, width, count)
        if reports and (check["baseline_report_sha256"] != records[-1]["sha256"]
                        or report["identity"]["index_fingerprint"] != reports[0]["identity"]["index_fingerprint"]
                        or any(report[k] != reports[0][k]
                               for k in ("model", "policy", "adapter_sha256", "adapter_config_sha256"))):
            raise ValueError("Runs do not share the verified comparison history, index and model")
        records.append({"rerank_candidates": width, "passages_returned": count, "sha256": check["report_sha256"]})
        reports.append(report)
    return reports, records


def saved_packets(root, report):
    key = report["identity"]["initial_sha256"]
    packets = {}
    for turn, run in enumerate(report["runs"], 1):
        path = root / "scratch/full-beir/rounds" / key[:16] / str(turn) / "input.json"
        packet = json.loads(path.read_bytes())["packet"]
        if packet["identity"] != report["identity"] or digest(packet) != run["packet_sha256"]:
            raise ValueError(f"Unverified search packet for round {turn}")
        # The last packet for each question contains all of its completed searches.
        packets.update((row["id"], row) for row in packet["rows"])
    return packets


def load_candidates(root, rows, identity):
    run = json.loads((root / "run.json").read_bytes())
    shards = json.loads((root / "catalog.json").read_bytes())["shards"]
    if verify_catalog(root, run, shards) != identity["index_fingerprint"]:
        raise ValueError("Dense catalog differs from the retrieval run")
    wanted = {t for r in rows for t in r["bm25"] + r["exact"]}
    docs, order = {}, {}
    for i, start in enumerate(range(0, run["count"], run["shard_size"])):
        fingerprint, passages, _ = read_shard(root, run, start)
        if fingerprint != shards[i]:
            raise ValueError("Dense shard differs from the catalog")
        for pos, doc in enumerate(passages, start):
            title = doc["title"]
            if title in wanted:
                order[title] = pos
                docs[title] = doc["text"]
    if docs.keys() != wanted or any(docs[p["title"]] != p["text"] for r in rows for p in r["passages"]):
        raise ValueError("Missing candidate or changed passage")
    return docs, order


def dense_reference(shards, queries, k):
    """Merge shard scores, breaking exact ties in corpus order."""
    scores = np.empty((len(queries), 0), dtype=np.float32)
    positions = np.empty(scores.shape, dtype=np.int64)
    with threadpool_limits(limits=4):
        for start, vectors in shards:
            block = queries @ vectors.T
            all_scores = np.concatenate([scores, block], axis=1)
            indices = np.broadcast_to(np.arange(start, start + len(vectors)), block.shape)
            candidates = np.concatenate([positions, indices], axis=1)
            top = np.argsort(-all_scores, axis=1, kind="stable")[:, :k]
            scores = np.take_along_axis(all_scores, top, axis=1)
            positions = np.take_along_axis(candidates, top, axis=1)
    return positions, scores


def support_metrics(rows, dev):
    recalls = []
    for row, example in zip(rows, dev, strict=True):
        titles = set(example["gold_titles"])
        recalls.append(len(titles.intersection(row)) / len(titles))
    return {"mean_support_title_recall": float(np.mean(recalls)),
            "all_support_titles_found": float(np.mean(np.array(recalls) == 1))}


def evaluation_suffix(rerank_candidates, passages_returned=3):
    if rerank_candidates not in (20, 40):
        raise ValueError("Expected 20 or 40 rerank candidates")
    if passages_returned not in (3, 5):
        raise ValueError("Expected 3 or 5 passages per search")
    suffix = "" if rerank_candidates == 20 else "_rrf40"
    return suffix if passages_returned == 3 else suffix + "_top5"


def length_order(pairs):
    return sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))


GROUPING_GAP = 0.1


def grouped_scores(model, pairs, *, fallback_gap=None, selective=False):
    # Character counts avoid a second tokenization. Restore fusion order for ties.
    order = length_order(pairs)
    scores, _ = model.score([pairs[i] for i in order])
    restored = [None] * len(pairs)
    for i, score in zip(order, scores, strict=True):
        restored[i] = score
    if fallback_gap is not None:
        if not np.isfinite(restored).all():
            raise ValueError("Invalid grouped reranker outputs")
        # Protect the order within the top three as well as the third-place cutoff.
        ranked = sorted(range(len(restored)), key=lambda i: -restored[i])
        close = [(i, j) for i, j in zip(ranked[:3], ranked[1:4])
                 if restored[i] - restored[j] <= fallback_gap]
        if close:
            if not selective:
                return model.score(pairs)[0]
            size = model.batch_size
            batches = {i // size for pair in close for i in pair}
            # More than one challenger can be within range of third place.
            if len(ranked) > 4:
                cutoff = restored[ranked[2]] - fallback_gap
                batches.update(i // size for i in ranked[4:] if restored[i] >= cutoff)
            # Keep the original padding and batch boundaries, including the short final batch.
            indices = [i for i in range(len(pairs)) if i // size in batches]
            retry, _ = model.score([pairs[i] for i in indices])
            if len(retry) != len(indices) or not np.isfinite(retry).all():
                raise ValueError("Invalid fallback reranker outputs")
            for i, value in zip(indices, retry):
                restored[i] = value
    return restored


class FullRetrieval:
    def __init__(self, root, client, *, rerank_candidates=20, passages_returned=3):
        self.root = root / "data/indexes/beir_hotpot_v1"
        self.cfg = yaml.safe_load((root / "configs/qdrant.hotpot.yaml").read_bytes())
        self.run = json.loads((self.root / "run.json").read_bytes())
        meta = json.loads((root / "data/processed/beir_hotpot_v1/corpus.meta.json").read_bytes())
        self.recipe = EmbeddingRecipe.from_config(self.cfg["embedding"])
        if (self.run["embedding_recipe"] != self.recipe.to_dict()
                or self.run["source"] != meta["fingerprint"] or self.run["count"] != meta["n_documents"]
                or meta["fingerprint"] != digest({k: v for k, v in meta.items() if k != "fingerprint"})):
            raise ValueError("Export and source identities differ")
        self.client = client
        self.name = collection_name(self.run)
        info = client.get_collection(self.name)
        check_schema(info, self.run)
        catalog = json.loads((self.root / "catalog.json").read_bytes())
        self.shards = catalog["shards"]
        self.fingerprint = verify_catalog(self.root, self.run, self.shards)
        if (not info.config.metadata.get("ready") or info.config.metadata.get("catalog") != self.fingerprint
                or client.count(self.name, exact=True).count != self.run["count"]):
            raise ValueError("Collection is incomplete or its catalog changed")
        self.bm25 = DiskBM25(self.root / "bm25", meta)
        self.titles = self.bm25.titles
        self.order = {title: i for i, title in enumerate(self.titles)}
        self.k = self.cfg["evaluation"]["top_k"]
        self.encoder = self.reranker = None
        self.identity = {"index_fingerprint": self.fingerprint, "document_count": len(self.titles),
            "collection": self.name, "bm25": self.bm25.manifest["fingerprint"],
            "reranker": self.cfg["reranker"], "bm25_candidates": 60, "dense_candidates": self.k,
            "rrf_constant": 60, "rerank_candidates": rerank_candidates,
            "passages_returned": passages_returned, "dense_mode": "exact"}

    def shard(self, start):
        fingerprint, docs, vectors = read_shard(self.root, self.run, start)
        if (self.shards[start // self.run["shard_size"]] != fingerprint
                or [d["title"] for d in docs] != self.titles[start:start + len(docs)]):
            raise ValueError("Lexical and dense index orders differ or a shard changed")
        return docs, vectors

    def reference(self, queries):
        def shards():
            for start in range(0, len(self.titles), self.run["shard_size"]):
                _, vectors = self.shard(start)
                yield start, vectors
        return dense_reference(shards(), queries, self.k)

    def encode(self, query):
        if self.encoder is None:
            self.encoder = BgeEncoder(self.recipe, device=self.cfg["embedding"]["device"], batch_size=1)
        return self.encoder.query(query)

    def dense(self, vector, ef=None):
        start = time.perf_counter()
        points = self.client.query_points(self.name, query=vector.tolist(), limit=self.k,
            search_params=models.SearchParams(exact=ef is None, hnsw_ef=ef),
            with_payload=["title", "corpus_order"], with_vectors=False).points
        elapsed = time.perf_counter() - start
        titles = []
        for p in points:
            title = p.payload["title"]
            if point_id(title) != str(p.id) or self.order[title] != p.payload["corpus_order"]:
                raise ValueError("Qdrant returned an unknown source")
            titles.append(title)
        if len(set(titles)) != self.k:
            raise ValueError("Incomplete or duplicate dense hits")
        return titles, [p.score for p in points], elapsed

    def fetch(self, titles):
        points = self.client.retrieve(self.name, [point_id(t) for t in titles],
                                      with_payload=True, with_vectors=False)
        payloads = {str(p.id): p.payload for p in points}
        return [self._doc(t, payloads[point_id(t)]) for t in titles]

    def _doc(self, title, payload):
        if title != payload["title"] or self.order[title] != payload["corpus_order"]:
            raise ValueError("Source order mismatch")
        return {"title": title, "text": payload["text"]}

    def verify_evidence(self, docs):
        by_shard = {}
        size = self.run["shard_size"]
        for d in docs:
            pos = self.order[d["title"]]
            by_shard.setdefault(pos - pos % size, {})[pos] = d
        for start, positions in by_shard.items():
            local, _ = self.shard(start)
            if any(local[pos-start] != d for pos, d in positions.items()):
                raise ValueError("Returned evidence differs from its local dense shard")

    def hybrid(self, question, query, dense_titles=None, *, initial, lexical_query=None):
        bm25, pool, ranked = self.rank_hybrid(question, query, dense_titles, initial=initial,
                                              lexical_query=lexical_query)
        return {"bm25": bm25, "pool": pool, "passages": ranked[:self.identity["passages_returned"]]}

    def rank_hybrid(self, question, query, dense_titles, *, initial, lexical_query=None):
        terms = query if lexical_query is None else lexical_query
        if dense_titles is None:
            # Keep the encoder and Qdrant on the caller. Join BM25 even if dense search fails.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="beir-bm25") as worker:
                pending = worker.submit(self.bm25.search, terms, 100)
                dense_titles, _, _ = self.dense(self.encode(query))
                lexical = pending.result()
        else:
            lexical = self.bm25.search(terms, 100)
        bm25 = [t for t, _ in sorted(lexical, key=lambda v: (-v[1], self.order[v[0]]))[:60]]
        pool = rrf_fuse([bm25, dense_titles], self.order, rrf_k=self.identity["rrf_constant"],
                        top_n=self.identity["rerank_candidates"])
        docs = self.fetch(pool)
        if self.reranker is None:
            self.reranker = CrossEncoderReranker(**self.cfg["reranker"], device=self.cfg["embedding"]["device"],
                                                max_length=512)
            if any(self.reranker.loading_info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError("The cross-encoder weights are incomplete")
        rank_q = question if initial else f"{question}\nSearch query: {query}"
        pairs = [[rank_q, f"{d['title']} {d['text']}"] for d in docs]
        if initial and self.identity.get("group_initial_by_length"):
            scores = grouped_scores(self.reranker, pairs, fallback_gap=self.identity.get("grouping_gap"),
                                    selective=self.identity.get("selective_fallback", False))
        else:
            scores, _ = self.reranker.score(pairs)
        if len(scores) != len(pool) or not np.isfinite(scores).all():
            raise ValueError("Invalid reranker outputs")
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
        return bm25, pool, [docs[i] for i in order]


@contextmanager
def open_retrieval(root, *, rerank_candidates=20, passages_returned=3):
    cfg = yaml.safe_load((root / "configs/qdrant.hotpot.yaml").read_bytes())
    client = QdrantClient(url=cfg["qdrant"]["url"], timeout=180)
    try:
        yield FullRetrieval(root, client, rerank_candidates=rerank_candidates, passages_returned=passages_returned)
    finally:
        client.close()

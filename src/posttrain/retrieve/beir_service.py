"""Serve the full HotpotQA index through the existing retrieval and generation APIs."""
import re
import threading
from types import SimpleNamespace

from qdrant_client import QdrantClient
import yaml

from posttrain.eval.beir import GROUPING_GAP, FullRetrieval
from posttrain.retrieve.beir_qdrant import check_schema
from posttrain.retrieve.qdrant import point_id
from posttrain.retrieve.service import RetrievalService, RetrievalUnavailable, SourceNotFound
from posttrain.retrieve.snapshot import digest


class BeirIndex(FullRetrieval):
    def check_collection(self):
        info = self.client.get_collection(self.name)
        check_schema(info, self.run)
        meta = info.config.metadata
        if (not meta.get("ready") or meta.get("catalog") != self.fingerprint
                or info.points_count != self.run["count"]):
            raise ValueError("Full collection changed or is incomplete")

    def retrieve_hybrid_rerank(self, question, query, *, initial):
        docs = self.hybrid(question, query, initial=initial)["passages"]
        self.verify_evidence(docs)
        return docs

    def source_by_id(self, source_id):
        points = self.client.retrieve(self.name, [source_id], with_vectors=False, with_payload=True)
        if not points:
            raise SourceNotFound(source_id)
        point, = points
        title = point.payload["title"]
        if str(point.id) != source_id or point_id(title) != source_id:
            raise ValueError("Source identity mismatch")
        doc = self._doc(title, point.payload)
        self.verify_evidence([doc])
        return doc


class BeirRetrievalService(RetrievalService):
    def __init__(self, index):
        self.env = index
        self.dense = SimpleNamespace(index=index)
        self._lock = threading.Lock()
        self._closed = False
        info = index.identity
        self._info = {
            "baseline_kind": "beir_hotpot_v1",
            "document_count": info["document_count"],
            "index_fingerprint": index.fingerprint,
            "pipeline_fingerprint": digest([info, {"reranker_max_length": 512}]),
            "embedding": {k: index.cfg["embedding"][k] for k in ("model_id", "revision")},
            "reranker": {k: info["reranker"][k] for k in ("model_id", "revision")},
            "retrieval": {k: info[k] for k in ("bm25_candidates", "dense_candidates", "rrf_constant",
                                                "rerank_candidates", "passages_returned", "dense_mode")},
            "answer_generation": False,
        }
        self._info["retrieval"]["reranker_max_length"] = 512
        if info.get("group_initial_by_length"):
            self._info["retrieval"]["group_initial_by_length"] = True
            if "grouping_gap" in info:
                self._info["retrieval"]["grouping_gap"] = info["grouping_gap"]
            if info.get("selective_fallback"):
                self._info["retrieval"]["selective_fallback"] = True

    def _clear_query_caches(self):
        # FullRetrieval keeps only the models and indexes between queries.
        pass

    def _has_title(self, title):
        return title in self.env.order

    def source(self, source_id):
        self.ready()
        try:
            doc = self.env.source_by_id(source_id)
        except SourceNotFound:
            raise
        except Exception as error:
            raise RetrievalUnavailable("Source verification failed") from error
        return {"index_fingerprint": self._info["index_fingerprint"], "source": self._source(doc)}

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self.env.client.close()
                self.env = self.dense = None


def load_beir_service(project_root, *, group_initial_by_length=False):
    cfg = yaml.safe_load((project_root / "configs/qdrant.hotpot.yaml").read_bytes())
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["reranker"]["revision"]):
        raise ValueError("Pin the reranker revision to a full commit hash")
    client = QdrantClient(url=cfg["qdrant"]["url"], timeout=30)
    try:
        index = BeirIndex(project_root, client)
        if group_initial_by_length:
            index.identity.update(group_initial_by_length=True, grouping_gap=GROUPING_GAP, selective_fallback=True)
        # Load both models and check the disk-backed search path before reporting readiness.
        index.retrieve_hybrid_rerank("HotpotQA", "HotpotQA", initial=True)
        return BeirRetrievalService(index)
    except Exception:
        client.close()
        raise

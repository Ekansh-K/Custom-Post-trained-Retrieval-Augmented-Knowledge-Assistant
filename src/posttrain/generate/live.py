"""Coordinate local retrieval and private notebook inference for one user."""
from contextlib import contextmanager, suppress
import threading
import time
import uuid

from posttrain.eval.beir_round import CONFIG_SHA256, restore_answer
from posttrain.generate.notebook import Notebook
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS, GenerationUnavailable
from posttrain.retrieve.service import RetrievalBusy, RetrievalUnavailable

ERRORS = {
    "adapter": "Attach the original Gated V2 notebook output and reconnect.",
    "gpu_count": "Start a Kaggle session with two T4 GPUs.",
    "gpu_memory": "The session has too little free GPU memory. Stop other GPU work and reconnect.",
    "load_failed": "Qwen could not load. Check the notebook's Internet access and GPU memory.",
}


class LiveGeneration:
    def __init__(self, retrieval, root):
        self.retrieval, self.root = retrieval, root
        self.notebook = None
        self._lock = threading.Lock()

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RetrievalBusy("The notebook is busy")
        try:
            yield
        finally:
            self._lock.release()

    def _check(self):
        if self.notebook:
            try:
                self.notebook.check_idle_connection()
            except Exception:
                self._drop()

    def status(self):
        if self.notebook and self._lock.acquire(blocking=False):
            try:
                self._check()
            finally:
                self._lock.release()
        ready = self.notebook is not None
        return {"ready": ready, "runtime": "kaggle", "model": dict(MODEL), "policy": POLICY,
                "blockers": [] if ready else [{"code": "disconnected", "message": "Connect a Kaggle session."}]}

    def connect(self, url):
        with self._exclusive():
            if self.notebook:
                raise GenerationUnavailable("Disconnect the current session first.")
            try:
                notebook = Notebook(url)
            except (ValueError, TypeError):
                raise GenerationUnavailable("Use the VS Code compatible URL from Kaggle Jupyter Server.") from None
            try:
                hello = notebook.start(self.root)
                if hello != {"ready": True, "adapter": ADAPTER_SHA256, "config": CONFIG_SHA256}:
                    raise GenerationUnavailable(ERRORS.get(hello.get("error"), "Check the original adapter and GPUs."))
            except Exception as error:
                with suppress(Exception):
                    notebook.close()
                if isinstance(error, GenerationUnavailable):
                    raise
                code = error.errno if isinstance(error, ConnectionRefusedError) else getattr(error, "status_code", None)
                if not isinstance(code, int) or not 300 <= code < 600:
                    code = None
                message = (f"Kaggle returned HTTP {code}. Check the current session URL." if code else
                           f"Qwen startup failed ({type(error).__name__}). Check the session, Internet and two T4 GPUs.")
                raise GenerationUnavailable(message) from None
            self.notebook = notebook
            return self.status()

    def _drop(self):
        old, self.notebook = self.notebook, None
        if old:
            with suppress(Exception):
                old.close()

    def close(self):
        with self._lock:
            self._drop()

    def disconnect(self):
        with self._exclusive():
            self._drop()
            return self.status()

    def answer(self, question):
        with self._exclusive():
            self._check()
            if not self.notebook:
                raise GenerationUnavailable("Connect a Kaggle session first.")
            start = time.monotonic()
            deadline = start + 160
            info = self.retrieval.describe()
            identity = {k: info[k] for k in ("index_fingerprint", "pipeline_fingerprint")}
            with self.retrieval.inference_session() as env:
                def search(query, initial):
                    docs = env.retrieve_hybrid_rerank(question, query, initial=initial)
                    verified = self.retrieval.dense.index.fetch([doc["title"] for doc in docs])
                    passages = [{"title": doc["title"], "text": doc["text"]} for doc in docs]
                    if passages != [{"title": doc["title"], "text": doc["text"]} for doc in verified]:
                        raise RetrievalUnavailable("Source text changed")
                    return passages

                try:
                    initial = search(question, True)
                except Exception:
                    raise RetrievalUnavailable("Initial retrieval failed") from None
                row = {"id": uuid.uuid4().hex, "question": question, "initial": initial, "followups": {}}
                queries = []
                try:
                    result = self.notebook.turn({"identity": identity, "rows": [row]}, deadline)
                    while "query" in result:
                        query = result["query"]
                        if (len(queries) >= SETTINGS["max_searches"] or not isinstance(query, str)
                                or not query.strip() or len(query) > 2000):
                            raise ValueError("Invalid follow-up")
                        queries.append(query)
                        docs = search(query, False)
                        row["followups"][query] = docs
                        result = self.notebook.turn({"passages": docs}, deadline)
                    if result["response"]["search_queries"] != queries:
                        raise ValueError("Search history mismatch")
                    response = restore_answer(row, result, identity)
                    response["elapsed_ms"] = (time.monotonic() - start) * 1000
                    return response
                except Exception:
                    # An interrupted worker may still be waiting for a previous question's evidence.
                    self._drop()
                    raise GenerationUnavailable("The live answer could not be verified. Reconnect Kaggle.") from None

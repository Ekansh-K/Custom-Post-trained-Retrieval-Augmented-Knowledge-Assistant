"""Run the unchanged gated policy on verified search results from the local Qdrant server."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

from posttrain.api.schemas import AnswerResponse
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.service import RetrievalService, RetrievalUnavailable
from posttrain.retrieve.snapshot import digest, file_digest, write_json
from posttrain.rl.gated_eval_runner import deduplicate_passages

CONFIG_SHA256 = "c0807042a5f88b3d88e31279d4e1382e031923b17af97421bcf70414bbbc0fff"


class SearchPacket:
    """A cache miss pauses this question until its exact query runs locally."""
    _source = staticmethod(RetrievalService._source)

    def __init__(self, identity):
        self.identity = identity
        self.dense = SimpleNamespace(index=self)

    def describe(self):
        return self.identity

    def select(self, row):
        self.row = row
        self.requested = None
        self.used = {}

    def inference_session(self):
        return nullcontext(self)

    def retrieve_hybrid_rerank(self, question, query, *, initial):
        if self.row["question"] != question or (initial and question != query):
            raise ValueError("Question changed")
        if initial:
            docs = self.row["initial"]
        elif query in self.row["followups"]:
            docs = self.row["followups"][query]
        else:
            self.requested = query
            raise RetrievalUnavailable("Follow-up needs a full-index search")
        for doc in docs:
            if self.used.setdefault(doc["title"], doc) != doc:
                raise ValueError("Conflicting source text")
        return docs

    def fetch(self, titles):
        return [self.used[t] for t in titles]


def run_round(packet, retrieval, generator):
    results = []
    for row in packet["rows"]:
        retrieval.select(row)
        try:
            response = generator.answer(row["question"])
        except RetrievalUnavailable:
            if not retrieval.requested:
                raise
            result = {"id": row["id"], "requested": retrieval.requested}
        else:
            AnswerResponse.model_validate(response)
            result = {"id": row["id"], "evidence_sha256": digest(response.pop("passages")),
                      "response": response}
        results.append(result)
        print(f"{len(results)} / {len(packet['rows'])}", flush=True)
    return results


def restore_answer(row, result, identity):
    response = dict(result["response"])
    extra = [p for query in response["search_queries"] for p in row["followups"][query]]
    docs = deduplicate_passages(row["initial"], extra, max_passages=SETTINGS["max_passages"])
    passages = [{**RetrievalService._source(d), "rank": i} for i, d in enumerate(docs, 1)]
    expected = digest([identity["pipeline_fingerprint"], MODEL, ADAPTER_SHA256, SETTINGS])
    if (row["id"] != result["id"] or row["question"] != response["question"]
            or response["model"] != MODEL or response["policy"] != POLICY
            or response["index_fingerprint"] != identity["index_fingerprint"]
            or response["pipeline_fingerprint"] != expected
            or response["abstained"] != (not response["answer"])
            or digest(passages) != result["evidence_sha256"]):
        raise ValueError("Answer identity or retrieved evidence differs")
    response["passages"] = passages
    AnswerResponse.model_validate(response)
    return response


def find_adapter(inputs):
    candidates = [p.parent for p in inputs.rglob("adapter_model.safetensors")
                  if file_digest(p) == ADAPTER_SHA256]
    if len(candidates) != 1 or file_digest(candidates[0] / "adapter_config.json") != CONFIG_SHA256:
        raise ValueError("Attach the original Gated V2 notebook output")
    return candidates[0]


def run_job(root, inputs, output, package_sha):
    import yaml
    from posttrain.generate.service import inspect_runtime, load_generation_service

    packet = json.loads((root / "packet.json").read_bytes())
    cfg = yaml.safe_load((root / "configs/generation.hotpot.yaml").read_bytes())
    cfg["adapter_dir"] = str(find_adapter(inputs))
    config_path = root / "configs/generation.kaggle.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    retrieval = SearchPacket(packet["identity"])
    runtime = inspect_runtime()
    model = load_generation_service(config_path, retrieval, project_root=root)
    if not model.status()["ready"]:
        raise RuntimeError(model.status())
    try:
        results = run_round(packet, retrieval, model)
        report = {"packet_sha256": digest(packet), "package_sha256": package_sha,
                  "adapter_sha256": ADAPTER_SHA256, "adapter_config_sha256": CONFIG_SHA256,
                  "runtime": runtime, "results": results}
        write_json(output, report)
        print("Completed", len(results), "Pending follow-ups", sum("requested" in r for r in results))
    finally:
        model.close()


if __name__ == "__main__":
    import sys

    run_job(Path.cwd(), Path("/kaggle/input"), Path("/kaggle/working/beir-round.json"), sys.argv[1])

"""Resume generation evaluation on the frozen reconstructed development split."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from posttrain.api.schemas import AnswerRequest, AnswerResponse
from posttrain.eval.metrics import exact_match, token_f1
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.snapshot import digest, write_json


def evaluate_development(api, *, project_root, output_dir, limit=None, run_metadata=None):
    root, output = Path(project_root), Path(output_dir)
    source = root / "data/processed/hotpot_qdrant_v1"
    manifest = json.loads((source / "manifest.json").read_bytes())
    rows = json.loads((source / "dev.json").read_bytes())
    index = json.loads((root / "data/indexes/hotpot_qdrant_v1/artifact.json").read_bytes())
    if (manifest["baseline_kind"] != "reconstructed_public_train_v1"
            or len(rows) != manifest["dev_count"] or len(rows) != 256
            or digest(rows) != manifest["dev_sha256"]
            or digest([r["id"] for r in rows]) != manifest["dev_ids_sha256"]
            or len({r["id"] for r in rows}) != len(rows)
            or index["source_corpus_sha256"] != manifest["corpus_sha256"]):
        raise ValueError("The frozen reconstructed development snapshot does not match its manifest")
    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= len(rows):
            raise ValueError("limit must select between 1 and 256 development questions")
        rows = rows[:limit]
    questions = {row["id"]: AnswerRequest(question=row["question"]).question for row in rows}
    corpus, generation = api("/v1/corpus"), api("/v1/generation")
    if (corpus["index_fingerprint"] != index["index_fingerprint"]
            or corpus["document_count"] != manifest["corpus_count"]
            or not generation["ready"] or generation["model"] != MODEL or generation["policy"] != POLICY):
        raise ValueError("The API must serve the frozen index and original generation policy")
    pipeline = digest([corpus["pipeline_fingerprint"], MODEL, ADAPTER_SHA256, SETTINGS])
    metadata = run_metadata or {}
    preflight = metadata.get("preflight", {})
    identity = {"dev_sha256": manifest["dev_sha256"], "dev_ids_sha256": manifest["dev_ids_sha256"],
                "selected_ids_sha256": digest([r["id"] for r in rows]), "question_count": len(rows),
                "index_fingerprint": index["index_fingerprint"], "pipeline_fingerprint": pipeline,
                "model": MODEL, "policy": POLICY, "adapter_sha256": ADAPTER_SHA256,
                "settings": SETTINGS, "adapter_config_sha256": preflight.get("adapter_config_sha256"),
                "run_metadata": {k: v for k, v in metadata.items() if k != "preflight"}}
    run_path = output / "run.json"
    if run_path.exists():
        if json.loads(run_path.read_bytes()) != identity:
            raise ValueError("Resume identity differs; use a separate output directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("An existing output directory must contain its run identity")
        write_json(run_path, identity)
    fingerprint = digest(identity)
    results = []

    def validate_response(response, question):
        AnswerResponse.model_validate(response)
        if response["question"] != question:
            raise ValueError("An answer does not match the API-normalized question")
        if (response["model"] != MODEL or response["policy"] != POLICY
                or response["index_fingerprint"] != index["index_fingerprint"]
                or response["pipeline_fingerprint"] != pipeline
                or response["abstained"] != (not bool(response["answer"]))):
            raise ValueError("An answer does not match the selected question or runtime identity")
        for rank, passage in enumerate(response["passages"], 1):
            if passage["rank"] != rank or passage["source_url"] != f"/v1/sources/{passage['source_id']}":
                raise ValueError("Evidence rank or source URL is invalid")
            verified = api(passage["source_url"])
            if (verified["index_fingerprint"] != index["index_fingerprint"]
                    or verified["source"] != {k: v for k, v in passage.items() if k != "rank"}):
                raise ValueError("Returned evidence does not match the source endpoint")

    def summary():
        n = len(results)
        return {"scope": "reconstructed development evaluation" if limit is None else "development smoke only",
                "historical_experiment_reproduced": False, "reserved_final_test_executed": False,
                "training_executed": False, "complete": n == len(rows), "expected_questions": len(rows),
                "completed_questions": n, "run_fingerprint": fingerprint, "identity": identity,
                "generation": generation, "corpus": corpus, "preflight": preflight,
                "metrics": {"exact_matches": sum(r["em"] for r in results),
                            "em": sum(r["em"] for r in results) / n if n else None,
                            "mean_f1": sum(r["f1"] for r in results) / n if n else None,
                            "abstentions": sum(r["response"]["abstained"] for r in results),
                            "followup_searches": sum(len(r["response"]["search_queries"]) for r in results),
                            "questions_with_followups": sum(bool(r["response"]["search_queries"]) for r in results),
                            "verified_sources": sum(len(r["response"]["passages"]) for r in results),
                            "stop_reasons": dict(Counter(r["response"]["stop_reason"] for r in results))},
                "results": results}

    try:
        for position, row in enumerate(rows):
            path = output / "results" / f"{position:04d}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                if (saved["run_fingerprint"] != fingerprint or saved["id"] != row["id"]
                        or saved["question"] != row["question"] or saved["gold"] != row["answer"]):
                    raise ValueError("A saved result does not match this evaluation run")
                response = saved["response"]
            else:
                response = api("/v1/answer", {"question": questions[row["id"]]})
            validate_response(response, questions[row["id"]])
            record = {"run_fingerprint": fingerprint, "id": row["id"], "question": row["question"],
                      "gold": row["answer"], "em": exact_match(response["answer"], row["answer"]),
                      "f1": token_f1(response["answer"], row["answer"]), "response": response}
            write_json(path, record)
            results.append(record)
            write_json(output / "summary.json", summary())
            print(json.dumps({"completed": len(results), "total": len(rows), "id": row["id"],
                              "em": record["em"], "f1": record["f1"],
                              "followups": len(response["search_queries"])}, ensure_ascii=False), flush=True)
    finally:
        write_json(output / "summary.json", summary())
    return summary()

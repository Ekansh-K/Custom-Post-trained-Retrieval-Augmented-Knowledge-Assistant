from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from posttrain.eval.generation import evaluate_development
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.service import RetrievalService
from posttrain.retrieve.snapshot import digest, write_json


@pytest.fixture
def evaluation(tmp_path):
    rows = [{"id": str(i), "question": f"Who wrote film {i} café?", "answer": "Ada"} for i in range(256)]
    source = tmp_path / "data/processed/hotpot_qdrant_v1"
    write_json(source / "dev.json", rows)
    write_json(source / "manifest.json", {"baseline_kind": "reconstructed_public_train_v1", "dev_count": 256,
        "dev_sha256": digest(rows), "dev_ids_sha256": digest([r["id"] for r in rows]),
        "corpus_sha256": "corpus", "corpus_count": 1})
    write_json(tmp_path / "data/indexes/hotpot_qdrant_v1/artifact.json",
        {"source_corpus_sha256": "corpus", "index_fingerprint": "index"})
    passage = RetrievalService._source({"title": "Film", "text": "Ada wrote the film."})
    pipeline = digest(["retrieval", MODEL, ADAPTER_SHA256, SETTINGS])

    class API:
        fail = None
        bad_source = False
        calls = []

        def __call__(self, path, body=None):
            if path == "/v1/corpus":
                return {"index_fingerprint": "index", "pipeline_fingerprint": "retrieval", "document_count": 1}
            if path == "/v1/generation":
                return {"ready": True, "model": MODEL, "policy": POLICY}
            if path == passage["source_url"]:
                return {"index_fingerprint": "wrong" if self.bad_source else "index", "source": passage}
            assert path == "/v1/answer"
            self.calls.append(body["question"])
            if body["question"] == self.fail:
                raise RuntimeError("Interrupted")
            return {"request_id": "d31b1f14-9bb1-4526-9422-7b1ba42f55d5", "question": body["question"],
                    "search_type": "answer", "answer": "Ada", "abstained": False, "stop_reason": "answer",
                    "search_queries": ["Ada"], "model": deepcopy(MODEL), "policy": POLICY,
                    "index_fingerprint": "index", "pipeline_fingerprint": pipeline, "elapsed_ms": 12,
                    "passages": [{**passage, "rank": 1}]}

    return tmp_path, rows, API()


def test_interrupted_evaluation_resumes_without_regenerating_verified_answers(evaluation):
    root, rows, api = evaluation
    output = root / "output"
    api.fail = rows[1]["question"]
    with pytest.raises(RuntimeError, match="Interrupted"):
        evaluate_development(api, project_root=root, output_dir=output, limit=2)
    partial = json.loads((output / "summary.json").read_bytes())
    assert partial["completed_questions"] == 1 and not partial["complete"]
    api.fail = None
    report = evaluate_development(api, project_root=root, output_dir=output, limit=2)
    assert api.calls == [rows[0]["question"], rows[1]["question"], rows[1]["question"]]
    assert report["complete"] and report["metrics"]["em"] == 1
    assert report["metrics"]["followup_searches"] == 2 and report["metrics"]["verified_sources"] == 2
    evaluate_development(api, project_root=root, output_dir=output, limit=2)
    assert len(api.calls) == 3


def test_resume_rejects_changed_run_identity_before_generation(evaluation):
    root, _, api = evaluation
    evaluate_development(api, project_root=root, output_dir=root / "output", limit=1)
    with pytest.raises(ValueError, match="Resume identity"):
        evaluate_development(api, project_root=root, output_dir=root / "output", limit=2)
    assert len(api.calls) == 1


def test_changed_development_input_is_rejected_before_api_calls(evaluation):
    root, rows, api = evaluation
    rows[0]["answer"] = "Changed"
    write_json(root / "data/processed/hotpot_qdrant_v1/dev.json", rows)
    with pytest.raises(ValueError, match="frozen reconstructed"):
        evaluate_development(api, project_root=root, output_dir=root / "output")
    assert api.calls == []


def test_unverified_evidence_is_not_saved_as_a_completed_question(evaluation):
    root, _, api = evaluation
    api.bad_source = True
    with pytest.raises(ValueError, match="source endpoint"):
        evaluate_development(api, project_root=root, output_dir=root / "output", limit=1)
    report = json.loads((root / "output/summary.json").read_bytes())
    assert report["completed_questions"] == 0 and not report["complete"]
    assert not (root / "output/results/0000.json").exists()


def test_resume_rejects_a_result_for_a_different_question(evaluation):
    root, _, api = evaluation
    output = root / "output"
    evaluate_development(api, project_root=root, output_dir=output, limit=1)
    path = output / "results/0000.json"
    saved = json.loads(path.read_bytes())
    saved["question"] = "Different question"
    write_json(path, saved)
    with pytest.raises(ValueError, match="saved result"):
        evaluate_development(api, project_root=root, output_dir=output, limit=1)
    assert len(api.calls) == 1


def test_resume_allows_new_free_memory_but_rejects_changed_adapter_config(evaluation):
    root, _, api = evaluation
    output = root / "output"
    metadata = {"package_sha256": "package", "preflight": {"adapter_config_sha256": "original", "free_gib": 14}}
    evaluate_development(api, project_root=root, output_dir=output, limit=1, run_metadata=metadata)
    metadata["preflight"]["free_gib"] = 13
    evaluate_development(api, project_root=root, output_dir=output, limit=1, run_metadata=metadata)
    assert len(api.calls) == 1
    metadata["preflight"]["adapter_config_sha256"] = "different"
    with pytest.raises(ValueError, match="Resume identity"):
        evaluate_development(api, project_root=root, output_dir=output, limit=1, run_metadata=metadata)


def test_cli_uses_fresh_process_and_records_package_metadata(evaluation):
    root, _, api = evaluation

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(api(self.path))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.respond(api(self.path, body))

        def respond(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    metadata = root / "metadata.json"
    write_json(metadata, {"package_sha256": "test package"})
    cli = Path(__file__).resolve().parents[1] / "scripts/eval_generation_dev.py"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        command = [str(cli), "--base-url", f"http://127.0.0.1:{server.server_port}", "--limit", "1",
                   "--output", str(root / "output"), "--run-metadata", str(metadata)]
        code = ("import importlib.util, pathlib, sys; "
                f"spec=importlib.util.spec_from_file_location('evaluation_cli', {str(cli)!r}); "
                "module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
                f"module.ROOT=pathlib.Path({str(root)!r}); sys.argv={command!r}; module.main()")
        try:
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert result.returncode == 0, result.stderr
    report = json.loads((root / "output/summary.json").read_bytes())
    assert report["complete"] and report["completed_questions"] == 1
    assert report["identity"]["run_metadata"] == {"package_sha256": "test package"}


def test_api_question_normalization_preserves_frozen_question_and_hash(evaluation):
    root, rows, api = evaluation
    rows[0]["question"] = "  " + rows[0]["question"] + " \n"
    source = root / "data/processed/hotpot_qdrant_v1"
    write_json(source / "dev.json", rows)
    manifest = json.loads((source / "manifest.json").read_bytes())
    manifest["dev_sha256"] = digest(rows)
    write_json(source / "manifest.json", manifest)
    report = evaluate_development(api, project_root=root, output_dir=root / "output", limit=1)
    assert report["complete"]
    assert api.calls == [rows[0]["question"].strip()]
    assert report["results"][0]["question"] == rows[0]["question"]
    assert report["results"][0]["response"]["question"] == rows[0]["question"].strip()
    assert report["identity"]["dev_sha256"] == digest(rows)

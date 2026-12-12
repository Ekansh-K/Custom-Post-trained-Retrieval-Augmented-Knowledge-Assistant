from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading

import pytest
import yaml
from fastapi.testclient import TestClient

from posttrain.api.app import create_app
from posttrain.generate import service as module
from posttrain.generate.service import GenerationService, GenerationUnavailable, MODEL, POLICY
from test_env_upgrade import DummyTokenizer
from test_retrieval_api import retrieval


class Model:
    def __init__(self):
        self.enabled = True
        self.history = []

    def enable_adapter_layers(self):
        self.enabled = True
        self.history.append(True)

    def disable_adapter_layers(self):
        self.enabled = False
        self.history.append(False)


def scripted_generation(retrieval, *, fail=False, entered=None, release=None):
    model, tok = Model(), DummyTokenizer()
    turns = iter(["<think>private planner reasoning</think><search>Ada</search>",
                  "<answer>wrong planner answer</answer>", "<answer>1970</answer>"])

    def turn(model, tokenizer, history, budget, **kwargs):
        if entered is not None and not entered.is_set():
            entered.set()
            assert release.wait(5)
        if fail:
            raise RuntimeError("internal generation detail")
        assert budget == (128 if model.enabled else 256)
        text = next(turns)
        return tokenizer.encode(text), text, "tag"

    return GenerationService(retrieval, model=model, tokenizer=tok, turn_fn=turn), model


def test_original_gating_followups_and_verified_sources(retrieval):
    service, dense_calls, rerank_calls = retrieval
    generation, model = scripted_generation(service)
    app = create_app(service_factory=lambda: service, generation_factory=lambda _: generation)
    with TestClient(app) as http:
        assert http.get("/v1/generation").json()["ready"] is True
        assert http.get("/v1/corpus").json()["answer_generation"] is True
        response = http.post("/v1/answer", json={"question": "  Film birth year?  "})
        assert response.status_code == 200
        result = response.json()
        assert result["answer"] == "1970" and result["question"] == "Film birth year?"
        assert result["policy"] == POLICY and result["model"] == MODEL
        assert result["search_queries"] == ["Ada"] and result["abstained"] is False
        assert model.history == [False, True, True] and model.enabled
        assert dense_calls == ["Film birth year?", "Ada"]
        assert rerank_calls[-1][0][0] == "Film birth year?\nSearch query: Ada"
        assert "private planner reasoning" not in response.text
        for passage in result["passages"]:
            source = http.get(passage["source_url"]).json()["source"]
            assert source == {k: v for k, v in passage.items() if k != "rank"}
    assert generation.closed and app.state.generation is None


def test_generation_failure_restores_adapter_and_releases_shared_lock(retrieval):
    service, _, _ = retrieval
    generation, model = scripted_generation(service, fail=True)
    with pytest.raises(GenerationUnavailable, match="could not be generated"):
        generation.answer("Film birth year?")
    assert model.enabled and model.history == [False, True]
    assert not any((service.env.bm25_cache, service.env.hybrid_cache, service.env.rerank_cache))
    assert service.retrieve("Film")["passages"]


def test_inference_is_serialized_across_generation_and_retrieval(retrieval):
    service, _, _ = retrieval
    entered, release = threading.Event(), threading.Event()
    generation, _ = scripted_generation(service, entered=entered, release=release)
    with TestClient(create_app(service_factory=lambda: service, generation_factory=lambda _: generation)) as http:
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(http.post, "/v1/answer", json={"question": "Film birth year?"})
            try:
                assert entered.wait(5)
                assert http.post("/v1/answer", json={"question": "Film?"}).status_code == 429
                assert http.post("/v1/retrieve", json={"query": "Film"}).status_code == 429
                assert http.get("/healthz").status_code == 200
                assert http.get("/readyz").status_code == 200
            finally:
                release.set()
            assert running.result(timeout=5).status_code == 200


@pytest.mark.parametrize("body", [{}, {"question": " "}, {"question": "x" * 2001},
    {"question": 42}, {"question": "Film?", "adapter": "other"}])
def test_answer_validation_and_default_unavailability(retrieval, body):
    service, calls, _ = retrieval
    with TestClient(create_app(service_factory=lambda: service)) as http:
        assert http.post("/v1/answer", json=body).status_code == 422
        assert http.post("/v1/answer", json={"question": "Film?"}).status_code == 503
        assert http.get("/v1/generation").json()["ready"] is False
        assert http.get("/readyz").status_code == 200 and calls == []


def test_preflight_fails_before_model_loading_without_assets_or_gpus(tmp_path, monkeypatch):
    cfg = {"enabled": True, "policy": POLICY, "model": MODEL,
           "adapter_dir": "adapter", "adapter_file_sha256": module.ADAPTER_SHA256}
    path = tmp_path / "generation.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(module, "inspect_runtime", lambda: {"cuda_devices": []})
    monkeypatch.setattr(module, "load_qwen35_policy", lambda *a, **kw: pytest.fail("Model must not load"))
    generation = module.load_generation_service(path, object(), project_root=tmp_path)
    assert {b["code"] for b in generation.status()["blockers"]} == {"adapter_missing", "gpu_count"}


def test_preflight_checks_checkpoint_identity_and_compatible_memory(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = b"synthetic checkpoint for the loader contract test"
    checksum = hashlib.sha256(weights).hexdigest()
    monkeypatch.setattr(module, "ADAPTER_SHA256", checksum)
    (adapter / "adapter_model.safetensors").write_bytes(weights)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL["model_id"], "peft_type": "LORA"}))
    cfg = {"enabled": True, "policy": POLICY, "model": MODEL,
           "adapter_dir": "adapter", "adapter_file_sha256": checksum}
    runtime = {"cuda_devices": [{"free_gib": 11}, {"free_gib": 13}]}
    assert module.generation_preflight(cfg, project_root=tmp_path, runtime=runtime)["ready"]
    (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
    report = module.generation_preflight(cfg, project_root=tmp_path, runtime=runtime)
    assert [b["code"] for b in report["blockers"]] == ["adapter_checksum"]
    (adapter / "adapter_model.safetensors").write_bytes(weights)
    runtime["cuda_devices"][1]["free_gib"] = 6
    assert module.generation_preflight(cfg, project_root=tmp_path, runtime=runtime)["blockers"][0]["code"] == "gpu_memory"


def test_optional_generation_factory_failure_closes_retrieval(retrieval):
    service, _, _ = retrieval

    def fail(_):
        raise ValueError("Bad generation configuration")

    with pytest.raises(ValueError, match="configuration"):
        with TestClient(create_app(service_factory=lambda: service, generation_factory=fail)):
            pass
    assert service._closed

"""Serve the original gated Qwen policy without changing its training or prompts."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import logging
from pathlib import Path
import time
import uuid

import yaml

from posttrain.retrieve.service import RetrievalUnavailable
from posttrain.retrieve.snapshot import digest
from posttrain.rl.env_upgrade import rollout_upgraded
from posttrain.rl.gated_eval_runner import deduplicate_passages, extract_answer_single_turn
from posttrain.rl.upgraded_eval_runner import load_qwen35_policy

MODEL = {"model_id": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
ADAPTER_SHA256 = "67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6"
POLICY = "g2_gated_v2"
SETTINGS = {"max_context": 4096, "planner_tokens": 256, "extractor_tokens": 128,
            "max_observation_tokens": 768, "max_searches": 2, "max_passages": 9}
logger = logging.getLogger(__name__)


class GenerationUnavailable(Exception):
    """Original generation assets or runtime are unavailable."""


def inspect_runtime():
    import torch

    return {"cuda_devices": [{"name": torch.cuda.get_device_name(i),
            "free_gib": torch.cuda.mem_get_info(i)[0] / 1024**3}
            for i in range(torch.cuda.device_count())]}


def generation_preflight(cfg, *, project_root, runtime=None):
    blockers = []

    def block(code, message):
        blockers.append({"code": code, "message": message})

    if not cfg.get("enabled", False):
        return {"ready": False, "blockers": [{"code": "not_configured", "message": "Answer generation is not configured."}]}
    if cfg.get("model") != MODEL or cfg.get("policy") != POLICY:
        block("policy_mismatch", "Use the original pinned Qwen model and gated policy.")
    if cfg.get("adapter_file_sha256") != ADAPTER_SHA256:
        block("adapter_identity", "The original Gated V2 adapter checksum is required.")
    adapter = Path(project_root) / cfg.get("adapter_dir", "checkpoints/original-sft128")
    weights, config = adapter / "adapter_model.safetensors", adapter / "adapter_config.json"
    if not weights.is_file() or not config.is_file():
        block("adapter_missing", "The original adapter weights and configuration are required.")
    else:
        if hashlib.sha256(weights.read_bytes()).hexdigest() != ADAPTER_SHA256:
            block("adapter_checksum", "The adapter weights do not match the original Gated V2 checkpoint.")
        try:
            spec = json.loads(config.read_text(encoding="utf-8"))
            if spec.get("base_model_name_or_path") != MODEL["model_id"] or spec.get("peft_type") != "LORA":
                block("adapter_config", "The adapter must be a LoRA checkpoint for the pinned Qwen model.")
        except (OSError, ValueError):
            block("adapter_config", "The adapter configuration could not be read.")
    runtime = inspect_runtime() if runtime is None else runtime
    devices = runtime["cuda_devices"]
    if len(devices) < 2:
        block("gpu_count", "The original FP16 loader requires two CUDA GPUs.")
    elif devices[0]["free_gib"] < 10 or devices[1]["free_gib"] < 12:
        block("gpu_memory", "The original loader requires 10 GiB free on GPU 0 and 12 GiB on GPU 1.")
    return {"ready": not blockers, "blockers": blockers, "runtime": runtime}


class GenerationService:
    def __init__(self, retrieval, cfg=None, *, model=None, tokenizer=None, blockers=None, turn_fn=None):
        self.retrieval, self.cfg = retrieval, cfg or {}
        self.model, self.tokenizer, self.turn_fn = model, tokenizer, turn_fn
        self.blockers = blockers or []
        self.closed = False

    def status(self):
        ready = self.model is not None and self.tokenizer is not None and not self.closed and not self.blockers
        blockers = self.blockers or ([] if ready else [{"code": "not_configured", "message": "Answer generation is not configured."}])
        return {"ready": ready, "policy": POLICY, "model": dict(MODEL), "blockers": deepcopy(blockers)}

    def answer(self, question):
        if not self.status()["ready"]:
            raise GenerationUnavailable("Original answer generation is unavailable.")
        started = time.perf_counter()
        with self.retrieval.inference_session() as env:
            try:
                initial = env.retrieve_hybrid_rerank(question, question, initial=True)
                self.retrieval.dense.index.fetch([d["title"] for d in initial])
                extra = []

                def retrieve(query):
                    docs = env.retrieve_hybrid_rerank(question, query, initial=False)
                    self.retrieval.dense.index.fetch([d["title"] for d in docs])
                    extra.extend(docs)
                    return docs

                try:
                    self.model.disable_adapter_layers()
                    plan, _ = rollout_upgraded(self.model, self.tokenizer, question, initial, retrieve,
                        prompt_mode="explicit_think_2shot", max_context=4096, max_new_tokens=256,
                        max_observation_tokens=768, max_searches=2, graceful_stop=True,
                        sample=False, turn_fn=self.turn_fn)
                    self.model.enable_adapter_layers()
                    passages = deduplicate_passages(initial, extra, max_passages=9)
                    result = extract_answer_single_turn(self.model, self.tokenizer, question, passages,
                        max_context=4096, max_new_tokens=128, use_native_search_prompt=True, turn_fn=self.turn_fn)
                finally:
                    try:
                        self.model.enable_adapter_layers()
                    except Exception:
                        self.blockers = [{"code": "adapter_restore", "message": "The adapter could not be restored. Restart generation."}]
                        raise
                answer = result.final_answer or plan.final_answer or ""
                info = self.retrieval.describe()
                return {"request_id": str(uuid.uuid4()), "question": question, "search_type": "answer",
                    "answer": answer, "abstained": not bool(answer), "stop_reason": result.stop_reason,
                    "search_queries": list(plan.queries), "policy": POLICY, "model": dict(MODEL),
                    "index_fingerprint": info["index_fingerprint"],
                    "pipeline_fingerprint": digest([info["pipeline_fingerprint"], MODEL, ADAPTER_SHA256, SETTINGS]),
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "passages": [{**self.retrieval._source(d), "rank": i} for i, d in enumerate(passages, 1)]}
            except RetrievalUnavailable:
                raise
            except Exception as error:
                logger.warning("Generation failed", exc_info=error)
                raise GenerationUnavailable("The answer could not be generated. Try again.") from error

    def close(self):
        self.closed = True
        self.model = self.tokenizer = None


def load_generation_service(config_path, retrieval, *, project_root):
    if config_path is None:
        return GenerationService(retrieval)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    report = generation_preflight(cfg, project_root=project_root)
    if not report["ready"]:
        return GenerationService(retrieval, cfg, blockers=report["blockers"])
    try:
        model, tokenizer, _ = load_qwen35_policy({**cfg, "max_memory": {0: "10GiB", 1: "12GiB"}},
            adapter_dir=Path(project_root) / cfg["adapter_dir"])
        if not all(callable(getattr(model, name, None)) for name in ("enable_adapter_layers", "disable_adapter_layers")):
            raise ValueError("Loaded model does not support adapter gating")
        return GenerationService(retrieval, cfg, model=model, tokenizer=tokenizer)
    except Exception as error:
        logger.warning("Generation loading failed", exc_info=error)
        return GenerationService(retrieval, cfg, blockers=[{"code": "load_failed", "message": "Original generation could not load. Check the runtime logs."}])

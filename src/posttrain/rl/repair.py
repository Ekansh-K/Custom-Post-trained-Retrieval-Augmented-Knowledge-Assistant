"""Bounded reader/search policy experiments; no access to the final Hotpot set."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

from posttrain.data.hotpot import parse_example
from posttrain.eval.metrics import exact_match, paired_bootstrap_delta, token_f1, title_recall
from posttrain.generate.run import _render_prompt
from posttrain.rl.search_reward import search_reward
from posttrain.rl.trajectory import (
    action_logprobs, clipped_loss, group_advantages, rollout, search_prompt, supervised_search_trace,
)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare_data(cfg: dict, excluded_ids: list[str]) -> dict:
    from datasets import load_dataset

    raw = load_dataset(cfg["dataset_id"], cfg["dataset_config"],
                       revision=cfg["dataset_revision"], split="train", streaming=True)
    rows = []
    excluded = set(excluded_ids)
    needed = cfg["train_rows"] + cfg["dev_rows"] + cfg.get("audit_rows", 0)
    seen = set()
    for row in raw:
        ex = parse_example(row)
        if ex["id"] in excluded or ex["id"] in seen:
            continue
        seen.add(ex["id"])
        rows.append(ex)
        if len(rows) == needed:
            break
    if len(rows) != needed:
        raise ValueError("Insufficient disjoint training examples")
    random.Random(cfg["seed"]).shuffle(rows)
    train = rows[:cfg["train_rows"]]
    dev = rows[cfg["train_rows"]:cfg["train_rows"] + cfg["dev_rows"]]
    reserved = rows[cfg["train_rows"] + cfg["dev_rows"]:]
    train_texts = {fingerprint(r["question"].strip().lower()) for r in train}
    if any(fingerprint(r["question"].strip().lower()) in train_texts for r in dev):
        raise ValueError("Question content overlaps development data")
    # Public question contexts provide an answer-free, bounded retrieval corpus.
    # It intentionally differs from the historical full BEIR/hybrid corpus.
    corpus = {}
    # Reserve audit questions and labels, while retaining their public context
    # documents in the fixed candidate corpus for a later same-corpus audit.
    for row in rows:
        for p in row["paragraphs"]:
            corpus.setdefault(p["title"], {"doc_id": p["title"], "title": p["title"], "text": p["text"]})
    return {"train": train, "dev": dev, "corpus": list(corpus.values()),
            "split": "pinned Hotpot train prefix, shuffled before train/dev partition",
            "excluded_ids_hash": fingerprint(sorted(excluded)), "data_hash": fingerprint(train + dev),
            "excluded_ids": sorted(excluded), "reserved_audit_ids": [r["id"] for r in reserved]}


def load_model(cfg: dict):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": cfg["model_revision"], "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    loading = dict(kwargs)
    if cfg.get("load_in_4bit"):
        raise ValueError("Use a separately validated quantized model profile; this pilot uses float32")
    loading["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **loading)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.get("adapter"):
        model = PeftModel.from_pretrained(model, cfg["adapter"], is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"],
            target_modules=cfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]), lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return model, tok


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


@contextmanager
def frozen_weights(model, state):
    import torch

    current = adapter_state(model)
    params = dict(model.named_parameters())
    try:
        with torch.no_grad():
            for n, value in state.items():
                params[n].copy_(value)
        yield
    finally:
        with torch.no_grad():
            for n, value in current.items():
                params[n].copy_(value)


def state_hash(state) -> str:
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def make_environment(data: dict, cfg: dict, tok):
    from posttrain.retrieve.bm25 import Bm25Index

    corpus = data["corpus"]
    index = Bm25Index(corpus)
    by_title = {p["title"]: p for p in corpus}

    def retrieve(query):
        ranked = index.search(query, cfg["k"])
        return [{"title": title, "text": tok.decode(
            tok.encode(by_title[title]["text"], add_special_tokens=False)[:cfg["passage_tokens"]],
            skip_special_tokens=True)} for title, score in ranked]

    packs = {r["id"]: retrieve(r["question"]) for r in data["train"] + data["dev"]}
    for row in data["train"] + data["dev"]:
        for search in (True, False):
            prompt = _render_prompt(tok, tok, search_prompt(row["question"], packs[row["id"]], search=search))
            if len(tok.encode(prompt, add_special_tokens=False)) > cfg["max_prompt_tokens"]:
                raise ValueError(f"Prepared prompt exceeds frozen budget for {row['id']}")
    return retrieve, packs


def run_episode(model, tok, row, passages, retrieve, cfg, mode, *, sample):
    return rollout(model, tok, row["question"], passages, retrieve,
        max_context=cfg["max_context"], max_new_tokens=cfg["max_new_tokens"],
        max_observation_tokens=cfg["max_observation_tokens"], max_searches=cfg["max_searches"],
        sample=sample, search=mode == "search")


def evaluate(model, tok, rows, packs, retrieve, cfg, mode, *, stage="evaluation"):
    predictions = []
    started = time.monotonic()
    for row in rows:
        ep = run_episode(model, tok, row, packs[row["id"]], retrieve, cfg, mode, sample=False)
        predictions.append({"id": row["id"], "gold": row["answer"], "prediction": ep.final_answer,
            "em": exact_match(ep.final_answer, row["answer"]), "f1": token_f1(ep.final_answer, row["answer"]),
            "queries": ep.queries, "trajectory": ep.to_dict()})
        if len(predictions) % 16 == 0 or len(predictions) == len(rows):
            print(json.dumps({"stage": stage, "mode": mode, "evaluated": len(predictions),
                "total": len(rows), "seconds": time.monotonic() - started}), flush=True)
    return predictions


def train_groups(model, tok, rows, packs, retrieve, cfg, mode, destination, initial):
    import torch

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["learning_rate"], weight_decay=0)
    updates = 0
    started = time.monotonic()
    logs = []
    attempts = list(rows)
    random.Random(cfg["seed"]).shuffle(attempts)
    with (destination / "groups.jsonl").open("w") as stream:
        for attempt in range(cfg["max_attempts"]):
            if updates >= cfg["max_updates"] or time.monotonic() - started >= cfg["max_train_seconds"]:
                break
            row = attempts[attempt % len(attempts)]
            episodes = [run_episode(model, tok, row, packs[row["id"]], retrieve, cfg, mode, sample=True)
                        for _ in range(cfg["num_generations"])]
            rewards = [search_reward(ep.final_answer, row["answer"], ep.malformed,
                       format_penalty=cfg.get("format_penalty", 0.2)) for ep in episodes]
            advantages = group_advantages(rewards)
            record = {"attempt": attempt, "id": row["id"], "gold": row["answer"],
                "rewards": rewards, "advantages": advantages,
                "mixed": max(rewards) > min(rewards), "episodes": [ep.to_dict() for ep in episodes]}
            if record["mixed"]:
                model.eval()
                with torch.no_grad():
                    old = [action_logprobs(model, ep).detach() for ep in episodes]
                    with frozen_weights(model, initial):
                        reference = [action_logprobs(model, ep).detach() for ep in episodes]
                optimizer.zero_grad(set_to_none=True)
                model.train()
                loss_sum, kl_sum = 0.0, 0.0
                for ep, adv, prev, ref in zip(episodes, advantages, old, reference):
                    current = action_logprobs(model, ep)
                    loss, kl = clipped_loss(current, prev, ref, adv, clip=cfg["clip"], beta=cfg["beta"])
                    (loss / len(episodes)).backward()
                    loss_sum += float(loss.detach()) / len(episodes)
                    kl_sum += float(kl) / len(episodes)
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
                if not torch.isfinite(norm) or float(norm) <= 0:
                    raise RuntimeError("Mixed group did not produce a nonzero finite gradient")
                optimizer.step()
                updates += 1
                record.update(update=updates, grad_norm=float(norm), loss=loss_sum, kl=kl_sum,
                    old_logprobs=[x.cpu().tolist() for x in old],
                    reference_logprobs=[x.cpu().tolist() for x in reference])
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            logs.append({k: v for k, v in record.items() if k not in {"episodes", "old_logprobs", "reference_logprobs"}})
            print(json.dumps({"mode": mode, **logs[-1]}), flush=True)
    torch.save({"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python_rng": random.getstate(), "updates": updates, "attempts": len(logs)}, destination / "training_state.pt")
    return {"updates": updates, "attempts": len(logs), "training_seconds": time.monotonic() - started,
            "mixed_groups": sum(r["mixed"] for r in logs), "logs": logs}


def warmstart_search(model, tok, rows, packs, retrieve, cfg, arm):
    import torch

    traces = []
    for row in rows:
        trace = supervised_search_trace(tok, row, packs[row["id"]], retrieve, cfg)
        if trace is not None:
            traces.append({"id": row["id"], "trace": trace})
    if not any(t["trace"].queries for t in traces):
        raise ValueError("No evidence-verified search demonstrations fit the frozen budgets")
    write_json(arm / "supervised_traces.json", [{"id": r["id"], "trajectory": r["trace"].to_dict()}
                                               for r in traces])
    random.Random(cfg["seed"]).shuffle(traces)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=cfg.get("warmstart_lr", 1e-4), weight_decay=0)
    started = time.monotonic()
    logs = []
    for step in range(cfg["warmstart_steps"]):
        item = traces[(step + cfg.get("warmstart_offset", 0)) % len(traces)]
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = -action_logprobs(model, item["trace"]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite supervised loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
        if not torch.isfinite(norm) or float(norm) <= 0:
            raise RuntimeError("Supervised demonstration produced no finite gradient")
        opt.step()
        entry = {"stage": "supervised_format", "step": step, "id": item["id"],
                 "loss": float(loss.detach()), "grad_norm": float(norm)}
        print(json.dumps(entry), flush=True)
        logs.append(entry)
    model.save_pretrained(arm / "warmstart_adapter", safe_serialization=True)
    result = {"steps": len(logs), "verified_traces": len(traces),
        "traces_with_search": sum(bool(t["trace"].queries) for t in traces),
        "seconds": time.monotonic() - started, "logs": logs,
        "teacher": "gold supporting titles with all supporting sentences checked in visible evidence"}
    write_json(arm / "warmstart.json", result)
    return result


def run(cfg: dict, output: str, excluded_ids: list[str], *, prepared_data: dict | None = None):
    import gc
    import importlib.metadata
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "manifest.json").exists():
        raise FileExistsError("Refusing to overwrite an existing experiment")
    versions = {n: importlib.metadata.version(n) for n in ["torch", "transformers", "peft", "datasets", "bm25s"]}
    write_json(destination / "manifest.json", {"config": cfg, "versions": versions,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "purpose": cfg["claim"], "final_test_loaded": False})
    data = prepared_data or prepare_data(cfg, excluded_ids)
    if fingerprint(data["train"] + data["dev"]) != data["data_hash"]:
        raise ValueError("Prepared data content differs from its frozen hash")
    if set(r["id"] for r in data["train"] + data["dev"]) & (set(excluded_ids) | set(data.get("excluded_ids", []))):
        raise ValueError("Prepared data overlaps reserved Hotpot IDs")
    train_ids = {r["id"] for r in data["train"]}
    if train_ids & {r["id"] for r in data["dev"]}:
        raise ValueError("Train/dev IDs overlap")
    if {r["id"] for r in data["train"] + data["dev"]} & set(data.get("reserved_audit_ids", [])):
        raise ValueError("Prepared data overlaps the reserved audit split")
    write_json(destination / "data.json", data)
    results = {}
    for mode in cfg["modes"]:
        if mode not in {"reader", "search"}:
            raise ValueError("Unknown experiment mode")
        import numpy as np
        # Transformers set_seed can import TensorFlow and initialize a second
        # GPU allocator on Kaggle. Seed only the libraries this trainer uses.
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg["seed"])
        arm = destination / mode
        arm.mkdir()
        model, tok = load_model(cfg)
        import sys
        memory = {"tensorflow_loaded": "tensorflow" in sys.modules}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            memory.update(free_gb=free / 2**30, total_gb=total / 2**30,
                          torch_allocated_gb=torch.cuda.memory_allocated() / 2**30)
        write_json(arm / "runtime_memory.json", memory)
        retrieve, packs = make_environment(data, cfg, tok)
        retrieval_memory = {"jax_loaded": "jax" in sys.modules}
        if "jax" in sys.modules:
            retrieval_memory["jax_devices"] = [str(d) for d in sys.modules["jax"].devices()]
        if torch.cuda.is_available():
            retrieval_memory["free_gb"] = torch.cuda.mem_get_info()[0] / 2**30
            retrieval_memory["torch_allocated_gb"] = torch.cuda.memory_allocated() / 2**30
        write_json(arm / "retrieval_memory.json", retrieval_memory)
        write_json(arm / "evidence_packs.json", packs)
        warmstart = None
        if cfg.get("warmstart_steps", 0):
            if mode != "search":
                raise ValueError("Search-format supervision requires the search arm")
            write_json(arm / "before_warmstart.json", evaluate(model, tok, data["dev"], packs, retrieve, cfg, mode, stage="before_warmstart"))
            warmstart = warmstart_search(model, tok, data["train"], packs, retrieve, cfg, arm)
        initial = adapter_state(model)
        initial_hash = state_hash(initial)
        baseline = evaluate(model, tok, data["dev"], packs, retrieve, cfg, mode, stage="baseline")
        write_json(arm / "baseline.json", baseline)
        trained = train_groups(model, tok, data["train"], packs, retrieve, cfg, mode, arm, initial)
        model.save_pretrained(arm / "adapter", safe_serialization=True)
        tok.save_pretrained(arm / "adapter")
        after = evaluate(model, tok, data["dev"], packs, retrieve, cfg, mode, stage="after_rl")
        write_json(arm / "after.json", after)
        changed = state_hash(adapter_state(model)) != initial_hash
        control = None
        if cfg.get("sft_control_steps", 0):
            if not warmstart:
                raise ValueError("The supervised control requires a shared supervised starting adapter")
            control_dir = arm / "sft_control"
            control_dir.mkdir()
            final_hash = state_hash(adapter_state(model))
            # Run the control after RL so it cannot alter the sampled RL groups.
            with frozen_weights(model, initial):
                if state_hash(adapter_state(model)) != initial_hash:
                    raise RuntimeError("The supervised control did not restore the shared starting weights")
                control_cfg = {**cfg, "warmstart_steps": cfg["sft_control_steps"],
                    "warmstart_offset": warmstart["steps"]}
                control = warmstart_search(model, tok, data["train"], packs, retrieve, control_cfg, control_dir)
                control_predictions = evaluate(model, tok, data["dev"], packs, retrieve, cfg, mode, stage="sft_control")
                write_json(control_dir / "after.json", control_predictions)
                control.update(initial_adapter_hash=initial_hash,
                    after_em=sum(r["em"] for r in control_predictions) / len(control_predictions),
                    paired_vs_rl=paired_bootstrap_delta([r["em"] for r in control_predictions], [r["em"] for r in after]),
                    compute_matched=False)
                write_json(control_dir / "result.json", control)
            if state_hash(adapter_state(model)) != final_hash:
                raise RuntimeError("The supervised control changed the final RL weights")
        expected_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], torch_dtype=torch.float32)
        base.to("cuda" if torch.cuda.is_available() else "cpu")
        reloaded = PeftModel.from_pretrained(base, arm / "adapter")
        loaded_state = get_peft_model_state_dict(reloaded)
        exact_reload = set(expected_state) == set(loaded_state) and all(
            torch.equal(v, loaded_state[k].cpu()) for k, v in expected_state.items())
        if not exact_reload:
            raise RuntimeError("Saved adapter failed exact tensor restoration")
        reload_preds = evaluate(reloaded, tok, data["dev"], packs, retrieve, cfg, mode, stage="reload")
        same_outputs = [r["trajectory"]["input_ids"] for r in after] == [r["trajectory"]["input_ids"] for r in reload_preds]
        if not same_outputs:
            raise RuntimeError("Deterministic outputs changed after reloading onto a fresh base")
        write_json(arm / "reload.json", reload_preds)
        result = {**trained, "warmstart": warmstart, "sft_control": control,
            "initial_adapter_hash": initial_hash, "adapter_changed": changed,
            "exact_reload": exact_reload, "same_reload_outputs": same_outputs,
            "baseline_em": sum(r["em"] for r in baseline) / len(baseline),
            "after_em": sum(r["em"] for r in after) / len(after),
            "paired_em": paired_bootstrap_delta([r["em"] for r in baseline], [r["em"] for r in after]),
            "baseline_search_fraction": sum(bool(r["queries"]) for r in baseline) / len(baseline),
            "after_search_fraction": sum(bool(r["queries"]) for r in after) / len(after),
            "mechanics_passed": trained["updates"] > 0 and changed and exact_reload and same_outputs,
            "performance_claim": False}
        write_json(arm / "result.json", result)
        results[mode] = result
        del reloaded, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_json(destination / "completed.json", {"modes": list(results),
        "mechanics_passed": all(r["mechanics_passed"] for r in results.values()),
        "performance_claim": False, "data_hash": data["data_hash"]})
    return results

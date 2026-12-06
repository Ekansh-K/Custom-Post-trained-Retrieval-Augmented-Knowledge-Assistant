"""Stage 1 Scaled <think>-RFT SFT trainer + locked-dev evaluator for Qwen3.5-9B on 2x T4.

Trains a rank-8 FP32 LoRA adapter on verified <think>+<search>+<answer> trajectories harvested
from unseen HotpotQA training questions, preserving strict prompt+observation masking and using
bounded FP16 AMP scale-reduction retries, then evaluates directly on the locked 256-question dev
benchmark under the upgraded 256-token Hybrid+Rerank+GracefulStop environment.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

from posttrain.rl.diagnose import crop_passages, distractors, matched_observation
from posttrain.rl.env_upgrade import HybridRerankEnvironment, crop_corpus_passages, rollout_upgraded, score_episode
from posttrain.rl.training_preflight import action_backward, attach_adapter, selected_action_scores
from posttrain.rl.trajectory import Trajectory, observation_ids
from posttrain.rl.upgraded_eval_runner import (
    CrossEncoderReranker,
    DenseRetriever,
    load_qwen35_policy,
    sanitize_loading_info,
    summarize_arm,
    write_json,
)


def build_rft_schedule(
    rft_traces: list[dict],
    *,
    max_history_tokens: int = 2816,
    max_action_tokens: int = 384,
    search_repeat: int = 2,
    epochs: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Filter valid verified <think> traces and build a deterministic multi-epoch training schedule."""
    clean: list[dict] = []
    for item in rft_traces:
        ep = item.get("episode", item)
        tr = ep["trajectory"]
        ids = tr["input_ids"]
        mask = tr["action_mask"]
        if len(ids) != len(mask) or len(ids) < 2 or mask[0] != 0:
            continue
        act_count = sum(mask)
        if act_count < 2 or act_count > max_action_tokens or len(ids) > max_history_tokens:
            continue
        if ep.get("em") != 1 or tr.get("malformed"):
            continue
        rec = {
            "id": ep["id"],
            "has_search": bool(tr.get("queries")),
            "input_ids": ids,
            "action_mask": mask,
            "action_tokens": act_count,
            "history_tokens": len(ids),
        }
        clean.append(rec)
        if rec["has_search"] and search_repeat > 1:
            for _ in range(search_repeat - 1):
                clean.append(dict(rec))
    schedule: list[dict] = []
    for ep_idx in range(max(1, int(epochs))):
        epoch_rows = [dict(r) for r in clean]
        random.Random(seed + ep_idx).shuffle(epoch_rows)
        schedule.extend(epoch_rows)
    return schedule


def device_safe_action_nll(model, input_ids: list[int], action_mask: list[int]):
    """Compute token-mean NLL strictly on action tokens using logits_to_keep to save 30-40x logit VRAM."""
    import torch
    import torch.nn.functional as F

    positions = [i - 1 for i, act in enumerate(action_mask) if act]
    if not positions or action_mask[0]:
        raise ValueError("Invalid action mask or zero action target tokens")
    if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
        first_device = model.get_input_embeddings().weight.device
    else:
        first_device = next(model.parameters()).device
    ids = torch.tensor([input_ids], dtype=torch.long, device=first_device)
    attn = torch.ones_like(ids)
    try:
        # Python list stays device-independent under Accelerate multi-GPU dispatch.
        logits = model(input_ids=ids, attention_mask=attn, use_cache=False, logits_to_keep=positions).logits[0].float()
        targets = ids[0, torch.tensor(positions, device=first_device) + 1].to(logits.device)
    except TypeError:
        full_logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        out_dev = full_logits.device
        pos_t = torch.tensor(positions, dtype=torch.long, device=out_dev)
        logits = full_logits[0, pos_t].float()
        targets = ids[0, pos_t.to(first_device) + 1].to(out_dev)
    loss = F.cross_entropy(logits, targets, reduction="mean")
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite forward loss")
    return loss


def lora_state_hash(model) -> str:
    import torch

    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if ".lora_" in name:
            digest.update(json.dumps([name, list(p.shape), str(p.dtype)]).encode())
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def train_rft_sft(
    model,
    schedule: list[dict],
    *,
    lr: float = 1e-5,
    grad_accum: int = 1,
    initial_amp_scale: float = 32.0,
    max_overflow_retries: int = 7,
    max_seconds: float = 7200.0,
    log_every: int = 16,
) -> dict:
    """Train LoRA parameters using the GPU-proven autocast + GradScaler action_backward path."""
    import torch

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found")
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available(), init_scale=initial_amp_scale)
    total_steps = len(schedule)
    warmup = max(1, int(0.08 * total_steps))

    def lr_scale(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.monotonic()
    updates = 0
    overflow_retries = 0
    logs: list[dict] = []

    def check_budget():
        if time.monotonic() - t0 > max_seconds:
            raise TimeoutError("Stage 1 SFT time cap reached")

    model.train()
    for step_idx, rec in enumerate(schedule):
        if time.monotonic() - t0 > max_seconds:
            break
        cur_lr = lr * lr_scale(step_idx)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if torch.cuda.is_available():
            _, loss, _, attempts = action_backward(
                model,
                rec,
                opt,
                scaler,
                max_retries=max_overflow_retries,
                min_scale=1.0,
                check_budget=check_budget,
            )
            overflow_retries += len(attempts)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            if not math.isfinite(gnorm):
                raise FloatingPointError(f"Non-finite clipped grad norm at step {step_idx + 1}")
            scaler.step(opt)
            scaler.update()
            cur_scale = float(scaler.get_scale())
            loss_val = float(loss.detach().item())
        else:
            opt.zero_grad(set_to_none=True)
            loss = device_safe_action_nll(model, rec["input_ids"], rec["action_mask"])
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
            opt.step()
            cur_scale = 1.0
            loss_val = float(loss.detach().item())

        updates += 1
        rec_log = {
            "step": updates,
            "total_steps": total_steps,
            "loss": round(loss_val, 4),
            "gnorm": round(gnorm, 4),
            "lr": round(cur_lr, 8),
            "scale": cur_scale,
            "overflow_retries": overflow_retries,
            "seconds": round(time.monotonic() - t0, 1),
        }
        logs.append(rec_log)
        if updates % log_every == 0 or updates == total_steps:
            print(json.dumps({"stage": "rft_sft", **rec_log}), flush=True)

    return {
        "updates": updates,
        "scheduled_steps": total_steps,
        "examples": len(schedule),
        "overflow_retries": overflow_retries,
        "final_scale": float(scaler.get_scale()) if torch.cuda.is_available() else 1.0,
        "train_seconds": round(time.monotonic() - t0, 2),
        "logs": logs,
    }


def run_think_rft_sft_and_eval(cfg: dict, rft_traces: list[dict], dev_data: dict, output_dir: str) -> dict:
    """End-to-end Stage 1 training on Kaggle 2x T4 followed by locked 256-dev evaluation."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    schedule = build_rft_schedule(
        rft_traces,
        max_history_tokens=cfg.get("max_train_history", 2816),
        max_action_tokens=cfg.get("max_train_actions", 384),
        search_repeat=cfg.get("search_repeat", 1),
        epochs=cfg.get("epochs", 1),
        seed=cfg.get("seed", 42),
    )
    if cfg.get("max_steps"):
        schedule = schedule[: int(cfg["max_steps"])]
    write_json(
        root / "train_manifest.json",
        {
            "experiment": cfg["experiment"],
            "unique_questions": len({r["id"] for r in schedule}),
            "scheduled_examples": len(schedule),
            "searched_examples": sum(r["has_search"] for r in schedule),
            "config": cfg,
        },
    )
    print(json.dumps({"stage": "loading_train_model", "scheduled_examples": len(schedule), "seconds": 0.0}), flush=True)

    spec = cfg["model"]
    tok = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"], trust_remote_code=False)
    conf = AutoConfig.from_pretrained(spec["model_id"], revision=spec["revision"], trust_remote_code=False)
    base_model, info = Qwen3_5ForCausalLM.from_pretrained(
        spec["model_id"],
        config=conf.text_config,
        revision=spec["revision"],
        trust_remote_code=False,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "9GiB", 1: "10GiB"},
        output_loading_info=True,
    )
    model = attach_adapter(base_model, rank=cfg.get("lora_r", 8))
    before_hash = lora_state_hash(model)

    train_stats = train_rft_sft(
        model,
        schedule,
        lr=cfg.get("lr", 1e-5),
        grad_accum=1,
        initial_amp_scale=cfg.get("initial_amp_scale", 32.0),
        max_seconds=cfg.get("train_max_seconds", 6000.0),
    )
    after_hash = lora_state_hash(model)
    assert after_hash != before_hash, "LoRA weights did not change during training"

    adapter_dir = root / "trained_adapter"
    model.save_pretrained(str(adapter_dir))
    train_stats["before_hash"] = before_hash
    train_stats["after_hash"] = after_hash
    write_json(root / "train_stats.json", train_stats)

    # Free training graph/optimizer, reload cleanly alongside dense + reranker for locked 256-dev eval
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print(json.dumps({"stage": "preparing_eval_retrievers", "seconds": round(time.monotonic() - started, 1)}), flush=True)
    passage_tokens = cfg["passage_tokens"]
    cropped = crop_corpus_passages(dev_data["corpus"], tok, passage_tokens)
    cropped_list = [cropped[d["title"]] for d in dev_data["corpus"]]
    dense = DenseRetriever(cfg["dense_model_id"], cropped_list, device="cuda:0", batch_size=128, max_length=passage_tokens)
    reranker = CrossEncoderReranker(cfg["reranker"]["model_id"], cfg["reranker"].get("revision"), device="cuda:0", batch_size=8, max_length=512)
    env = HybridRerankEnvironment(
        dev_data["corpus"], cropped, k=3, pool_k=20, bm25_pool_k=60, dense_pool_k=60, dense_search_fn=dense.search, rerank_score_fn=reranker.score
    )
    eval_cfg = {**cfg, "max_memory": {0: "10GiB", 1: "12GiB"}}
    eval_cfg.pop("adapter_file_sha256", None)
    eval_model, tok, _ = load_qwen35_policy(eval_cfg, adapter_dir=adapter_dir)

    dev_rows = dev_data["dev"]
    truths_by_id = {r["id"]: r for r in dev_rows}
    control_ids = set(dev_data.get("control_ids", []))
    run_controls = bool(cfg.get("run_controls", True)) and bool(control_ids)
    eval_dir = root / "dev_eval"
    eval_dir.mkdir(exist_ok=True)
    rows: list[dict] = []
    controls: list[dict] = []
    packs: dict[str, list[dict]] = {}
    t_ev = time.monotonic()
    for idx, truth in enumerate(dev_rows, 1):
        q = truth["question"]
        initial = env.retrieve_hybrid_rerank(q, q, initial=True)
        packs[truth["id"]] = initial
        retrieve = lambda sq, _q=q: env.retrieve_hybrid_rerank(_q, sq, initial=False)
        traj, obs = rollout_upgraded(
            eval_model,
            tok,
            q,
            initial,
            retrieve,
            prompt_mode="explicit_think_2shot",
            max_context=cfg["max_context"],
            max_new_tokens=cfg.get("max_new_tokens", 256),
            max_observation_tokens=cfg["max_observation_tokens"],
            max_searches=2,
            graceful_stop=True,
            sample=False,
        )
        ep = score_episode(truth, traj, obs)
        rows.append(ep)
        if run_controls and truth["id"] in control_ids:
            if traj.queries:
                def dist_obs_fn(tokenizer, real_docs, budget, _tid=truth["id"], _init=initial):
                    real_ids = observation_ids(tokenizer, real_docs, budget)
                    q_key = real_docs[0]["title"] if real_docs else ""
                    excl = {d["title"] for d in real_docs} | {d["title"] for d in _init}
                    dist_docs = crop_passages(
                        tokenizer, distractors(env.corpus, _tid, q_key, excl, 3), passage_tokens
                    )
                    return matched_observation(tokenizer, dist_docs, real_ids)

                c_traj, c_obs = rollout_upgraded(
                    eval_model,
                    tok,
                    q,
                    initial,
                    retrieve,
                    prompt_mode="explicit_think_2shot",
                    max_context=cfg["max_context"],
                    max_new_tokens=cfg.get("max_new_tokens", 256),
                    max_observation_tokens=cfg["max_observation_tokens"],
                    max_searches=2,
                    graceful_stop=True,
                    sample=False,
                    observation_fn=dist_obs_fn,
                )
                controls.append(score_episode(truth, c_traj, c_obs))
            else:
                controls.append({**ep, "reused_no_search": True})
        if idx % 16 == 0 or idx == len(dev_rows):
            write_json(eval_dir / "natural.json", rows)
            if controls:
                write_json(eval_dir / "controls.json", controls)
            em = sum(r["em"] for r in rows)
            print(json.dumps({"stage": "dev_eval", "done": idx, "total": len(dev_rows), "em_so_far": f"{em}/{idx} ({100*em/idx:.1f}%)", "seconds": round(time.monotonic() - started, 1)}), flush=True)

    summary = summarize_arm(rows, controls, truths_by_id, packs, tok)
    summary["eval_seconds"] = round(time.monotonic() - t_ev, 1)
    final = {
        "experiment": cfg["experiment"],
        "train": {k: v for k, v in train_stats.items() if k != "logs"},
        "dev_eval": summary,
        "total_seconds": round(time.monotonic() - started, 1),
        "completed": True,
    }
    write_json(root / "completed.json", final)
    print(json.dumps({"stage": "complete", "em": f"{summary['correct']}/{summary['n']} ({100*summary['em']:.2f}%)", "f1": round(summary["mean_f1"], 4), "seconds": final["total_seconds"]}), flush=True)
    return final

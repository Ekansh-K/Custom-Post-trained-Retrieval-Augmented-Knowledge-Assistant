"""Stage 2 Native-BF16 Multi-Turn Dr. GRPO / DAPO runner for Colab A100 / L40S / H100.

Optimizations for fast, high-signal A100 BF16 RL:
1. Batched Turn-1 generation across all G rollouts sharing the initial prompt (4x speedup,
   per-row exact stopping at first </search>, </answer>, or EOS so action masks have zero padding).
2. `flash-linear-attention` Triton kernels for fast Qwen3.5 linear attention prefill & backward.
3. Dual-adapter PeftModel (`policy` trainable FP32 LoRA + `ref` frozen Stage-1 LoRA) for
   microsecond k3 KL reference switching with zero CPU<->GPU copies.
4. `selected_action_scores` (`logits_to_keep`) for 40x lower LM-head VRAM and fast backward.
5. `length_norm=64.0` matching our 55-token median action length + `abstention_penalty=0.15`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.update(
    USE_TF="0",
    USE_FLAX="0",
    JAX_PLATFORMS="cpu",
    TOKENIZERS_PARALLELISM="false",
    WANDB_DISABLED="true",
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def lora_hash(model, adapter_name: str = "policy") -> str:
    import torch

    digest = hashlib.sha256()
    marker = f".{adapter_name}."
    for name, p in sorted(model.named_parameters()):
        if ".lora_" in name and marker in name:
            digest.update(json.dumps([name, list(p.shape), str(p.dtype)]).encode())
            digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def rollout_group_batched(
    model,
    tokenizer,
    question: str,
    initial_passages: list[dict],
    retrieve,
    *,
    group_size: int,
    prompt_mode: str,
    max_context: int,
    max_new_tokens: int,
    max_observation_tokens: int,
    max_searches: int,
    temperature: float,
    top_p: float,
):
    """Generate G multi-turn trajectories with batched Turn-1 decoding on the shared prefix."""
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    from posttrain.rl.env_upgrade import SEARCH_LIMIT_NOTICE, build_prompt
    from posttrain.rl.rft_pool_collector import sample_turn_with_temp
    from posttrain.rl.search_format import parse_model_turn
    from posttrain.rl.trajectory import Trajectory, _render_prompt, _text_tokenizer, observation_ids

    tok = _text_tokenizer(tokenizer)
    prompt_text = build_prompt(question, initial_passages, mode=prompt_mode)
    rendered = _render_prompt(tokenizer, tok, prompt_text)
    prefix = tok.encode(rendered, add_special_tokens=False)
    if len(prefix) >= max_context:
        raise ValueError(f"Initial prompt ({len(prefix)} tokens) exceeds max_context ({max_context})")

    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tok.eos_token_id
    eos_set = set(eos if isinstance(eos, list) else [eos])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos)

    L = len(prefix)
    done_len: list[int | None] = [None] * group_size
    done_reason: list[str] = ["length"] * group_size

    class BatchStopAction(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            cur_gen = input_ids.shape[1] - L
            all_done = True
            for i in range(group_size):
                if done_len[i] is not None:
                    continue
                last_id = int(input_ids[i, -1].item())
                text = tok.decode(input_ids[i, L:], skip_special_tokens=True).lower()
                if "</search>" in text or "</answer>" in text:
                    done_len[i] = cur_gen
                    done_reason[i] = "tag"
                elif last_id in eos_set:
                    done_len[i] = cur_gen
                    done_reason[i] = "eos"
                else:
                    all_done = False
            return torch.tensor([all_done], device=input_ids.device)

    room = min(max_context - L, max_new_tokens)
    gen_cfg = GenerationConfig(
        max_new_tokens=room,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=0,
        repetition_penalty=1.0,
        eos_token_id=eos,
        pad_token_id=pad_id,
        use_cache=True,
    )
    device = next(model.parameters()).device
    batch_ids = torch.tensor([prefix], dtype=torch.long, device=device).expand(group_size, -1).contiguous()
    model.eval()
    with torch.no_grad():
        out = model.generate(
            input_ids=batch_ids,
            attention_mask=torch.ones_like(batch_ids),
            generation_config=gen_cfg,
            stopping_criteria=StoppingCriteriaList([BatchStopAction()]),
        )

    trajs: list[Trajectory] = []
    max_turns = max_searches + 2
    for i in range(group_size):
        tr = Trajectory(list(prefix), [0] * L)
        n_toks = done_len[i] if done_len[i] is not None else (out.shape[1] - L)
        ids = out[i, L : L + n_toks].tolist()
        reason = done_reason[i]
        text = tok.decode(ids, skip_special_tokens=True)
        start = len(tr.input_ids)
        tr.append(ids, action=True)
        parsed = parse_model_turn(text)
        tr.turns.append({"start": start, "end": len(tr.input_ids), "text": text, "stop_reason": reason, "kind": parsed["kind"]})

        graceful_used = False
        finished = False
        if reason == "length":
            tr.stop_reason = "completion_limit"
            finished = True
        elif parsed["kind"] == "malformed":
            tr.malformed = True
            tr.stop_reason = "malformed"
            finished = True
        elif parsed["kind"] == "answer":
            tr.final_answer = parsed["answer"] or ""
            tr.stop_reason = "answer"
            finished = True
        else:
            query = parsed["query"]
            tr.queries.append(query)
            docs = retrieve(query)
            tr.retrieved_titles.extend(d["title"] for d in docs)
            obs_ids = observation_ids(tok, docs, max_observation_tokens)
            if len(tr.input_ids) + len(obs_ids) >= max_context:
                tr.stop_reason = "context_limit"
                finished = True
            else:
                tr.append(obs_ids, action=False)

        # Continue subsequent turns for rollouts that issued a search
        turn_idx = 1
        while not finished and turn_idx < max_turns:
            turn_idx += 1
            rm = max_context - len(tr.input_ids)
            if rm < 1:
                tr.stop_reason = "context_limit"
                break
            st = len(tr.input_ids)
            t_ids, t_text, t_reason = sample_turn_with_temp(
                model, tok, tr.input_ids, min(rm, max_new_tokens), sample=True, temperature=temperature, top_p=top_p
            )
            if not t_ids:
                tr.stop_reason = "malformed"
                tr.malformed = True
                break
            tr.append(t_ids, action=True)
            t_parsed = parse_model_turn(t_text)
            tr.turns.append({"start": st, "end": len(tr.input_ids), "text": t_text, "stop_reason": t_reason, "kind": t_parsed["kind"]})
            if t_reason == "length":
                tr.stop_reason = "completion_limit"
                break
            if t_parsed["kind"] == "malformed":
                tr.malformed = True
                tr.stop_reason = "malformed"
                break
            if t_parsed["kind"] == "answer":
                tr.final_answer = t_parsed["answer"] or ""
                tr.stop_reason = "answer_after_limit" if graceful_used else "answer"
                break
            if len(tr.queries) >= max_searches:
                if not graceful_used:
                    notice_ids = tok.encode(SEARCH_LIMIT_NOTICE, add_special_tokens=False)
                    if len(tr.input_ids) + len(notice_ids) >= max_context:
                        tr.stop_reason = "context_limit"
                        break
                    tr.append(notice_ids, action=False)
                    graceful_used = True
                    continue
                tr.stop_reason = "search_limit"
                break
            q2 = t_parsed["query"]
            tr.queries.append(q2)
            docs2 = retrieve(q2)
            tr.retrieved_titles.extend(d["title"] for d in docs2)
            obs2 = observation_ids(tok, docs2, max_observation_tokens)
            if len(tr.input_ids) + len(obs2) >= max_context:
                tr.stop_reason = "context_limit"
                break
            tr.append(obs2, action=False)
        else:
            if not finished and not tr.stop_reason:
                tr.stop_reason = "search_limit"
        trajs.append(tr)
    return trajs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/content/stage2_work"))
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--length-norm", type=float, default=64.0)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    work_dir: Path = args.work_dir
    data_dir = work_dir / "inputs"
    out_dir = work_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_dir / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    from posttrain.rl.diagnose import crop_passages, distractors, matched_observation, paired_contrast
    from posttrain.rl.dr_grpo_trainer import composite_search_reward, dr_grpo_advantages, dr_grpo_clipped_loss
    from posttrain.rl.env_upgrade import HybridRerankEnvironment, crop_corpus_passages, rollout_upgraded, score_episode
    from posttrain.rl.training_preflight import selected_action_scores
    from posttrain.rl.trajectory import observation_ids
    from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker, DenseRetriever, summarize_arm

    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    assert torch.cuda.is_bf16_supported() and vram_gb >= 38.0, f"Need >=38 GiB BF16 GPU, got {gpu_name} ({vram_gb:.1f} GiB)"
    print(json.dumps({"stage": "init", "gpu": gpu_name, "vram_gb": round(vram_gb, 1), "args": vars(args)}, default=str), flush=True)

    t0_all = time.monotonic()
    cfg = {
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "dense_model_id": "BAAI/bge-small-en-v1.5",
        "reranker_id": "BAAI/bge-reranker-v2-m3",
        "reranker_revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "passage_tokens": 256,
        "max_observation_tokens": 768,
        "max_context": 4096,
        "max_new_tokens": 256,
        "max_searches": 2,
        "prompt_mode": "explicit_think_2shot",
        "rl_lr": args.lr,
        "rl_group_size": args.group_size,
        "rl_max_updates": args.updates,
        "rl_length_norm": args.length_norm,
        "rl_clip_low": 0.20,
        "rl_clip_high": 0.28,
        "rl_beta": args.beta,
        "rl_temperature": 0.85,
        "rl_top_p": 0.95,
        "save_every": args.save_every,
        "seed": args.seed,
    }
    write_json(out_dir / "stage2_config.json", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "cfg": cfg})

    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], trust_remote_code=False)
    conf = AutoConfig.from_pretrained(cfg["model_id"], revision=cfg["revision"], trust_remote_code=False)
    base_model = Qwen3_5ForCausalLM.from_pretrained(
        cfg["model_id"],
        config=conf.text_config,
        revision=cfg["revision"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        trust_remote_code=False,
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    base_model.config.use_cache = False

    stage1_dir = data_dir / "stage1_think_rft_adapter"
    assert (stage1_dir / "adapter_config.json").exists(), f"Missing Stage 1 adapter at {stage1_dir}"
    model = PeftModel.from_pretrained(base_model, str(stage1_dir), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(stage1_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    trainable_params = []
    for name, p in model.named_parameters():
        if ".lora_" in name and ".policy." in name:
            p.requires_grad_(True)
            p.data = p.data.float()
            trainable_params.append(p)
        else:
            p.requires_grad_(False)
    assert trainable_params, "No trainable policy LoRA parameters found"
    before_hash = lora_hash(model, "policy")
    print(
        json.dumps(
            {
                "stage": "model_ready",
                "trainable_tensors": len(trainable_params),
                "trainable_params": sum(p.numel() for p in trainable_params),
                "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
                "before_hash": before_hash[:16],
                "seconds": round(time.monotonic() - t0_all, 1),
            }
        ),
        flush=True,
    )

    if not args.skip_train:
        pool_data = json.loads(next(data_dir.glob("rft-rl-pool-*.json")).read_text())
        pool_summary = json.loads((data_dir / "pool_completed.json").read_text())
        train_by_id = {r["id"]: r for r in pool_data["train"]}
        rl_ids = list(pool_summary["rl_mixed_f1_ids"])
        print(json.dumps({"stage": "loading_train_retrievers", "rl_pool_size": len(rl_ids), "corpus_size": len(pool_data["corpus"])}), flush=True)

        cropped_train = crop_corpus_passages(pool_data["corpus"], tok, cfg["passage_tokens"])
        dense = DenseRetriever(cfg["dense_model_id"], [cropped_train[d["title"]] for d in pool_data["corpus"]], device="cuda:0", batch_size=256)
        reranker = CrossEncoderReranker(cfg["reranker_id"], cfg["reranker_revision"], device="cuda:0", batch_size=32)
        env = HybridRerankEnvironment(
            pool_data["corpus"], cropped_train, k=3, pool_k=20, dense_search_fn=dense.search, rerank_score_fn=reranker.score
        )
        train_init_packs = {qid: env.retrieve_hybrid_rerank(train_by_id[qid]["question"], train_by_id[qid]["question"], initial=True) for qid in rl_ids}
        print(json.dumps({"stage": "rl_train_start", "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1024**3, 2), "seconds": round(time.monotonic() - t0_all, 1)}), flush=True)

        rl_opt = torch.optim.AdamW(trainable_params, lr=cfg["rl_lr"], weight_decay=0.0)
        warmup = min(8, max(1, cfg["rl_max_updates"] // 10))
        rl_rng = random.Random(cfg["seed"] + 100)
        order: list[str] = []
        updates = 0
        skipped = 0
        attempts = 0
        max_attempts = cfg["rl_max_updates"] * 4
        log_rows: list[dict] = []
        t_rl = time.monotonic()

        while updates < cfg["rl_max_updates"] and attempts < max_attempts:
            t_step = time.monotonic()
            if not order:
                order = list(rl_ids)
                rl_rng.shuffle(order)
            qid = order.pop()
            attempts += 1
            truth = train_by_id[qid]
            initial = train_init_packs[qid]
            retrieve = lambda sq, _q=truth["question"]: env.retrieve_hybrid_rerank(_q, sq, initial=False)

            model.set_adapter("policy")
            model.eval()
            model.config.use_cache = True
            trajs = rollout_group_batched(
                model,
                tok,
                truth["question"],
                initial,
                retrieve,
                group_size=cfg["rl_group_size"],
                prompt_mode=cfg["prompt_mode"],
                max_context=cfg["max_context"],
                max_new_tokens=cfg["max_new_tokens"],
                max_observation_tokens=cfg["max_observation_tokens"],
                max_searches=cfg["max_searches"],
                temperature=cfg["rl_temperature"],
                top_p=cfg["rl_top_p"],
            )
            rdicts = [composite_search_reward(tr, truth["answer"]) for tr in trajs]

            if any(sum(tr.action_mask) == 0 for tr in trajs):
                skipped += 1
                continue
            advs = dr_grpo_advantages([r["reward"] for r in rdicts], std_normalize=False)
            if advs is None:
                skipped += 1
                if skipped % 5 == 0:
                    print(json.dumps({"stage": "skip_zero_var", "updates": updates, "attempts": attempts, "skipped": skipped, "seconds": round(time.monotonic() - t_rl, 1)}), flush=True)
                continue

            model.config.use_cache = False
            old_lps, ref_lps = [], []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model.set_adapter("policy")
                model.eval()
                for tr in trajs:
                    lp, _ = selected_action_scores(model, {"input_ids": tr.input_ids, "action_mask": tr.action_mask})
                    old_lps.append(lp.detach())
                model.set_adapter("ref")
                model.eval()
                for tr in trajs:
                    lp, _ = selected_action_scores(model, {"input_ids": tr.input_ids, "action_mask": tr.action_mask})
                    ref_lps.append(lp.detach())

            model.set_adapter("policy")
            model.train()
            rl_opt.zero_grad(set_to_none=True)
            kls = []
            for tr, old_lp, ref_lp, adv in zip(trajs, old_lps, ref_lps, advs):
                if abs(adv) < 1e-12:
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    cur_lp, _ = selected_action_scores(model, {"input_ids": tr.input_ids, "action_mask": tr.action_mask})
                loss, kl = dr_grpo_clipped_loss(
                    cur_lp,
                    old_lp,
                    ref_lp,
                    adv,
                    length_norm=cfg["rl_length_norm"],
                    clip_low=cfg["rl_clip_low"],
                    clip_high=cfg["rl_clip_high"],
                    beta=cfg["rl_beta"],
                )
                (loss / len(trajs)).backward()
                kls.append(float(kl))

            step_next = updates + 1
            if step_next <= warmup:
                cur_lr = cfg["rl_lr"] * (step_next / warmup)
            else:
                prog = (step_next - warmup) / max(1, cfg["rl_max_updates"] - warmup)
                cur_lr = cfg["rl_lr"] * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in rl_opt.param_groups:
                pg["lr"] = cur_lr

            gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            assert torch.isfinite(gnorm), f"Non-finite RL grad norm: {gnorm}"
            rl_opt.step()
            rl_opt.zero_grad(set_to_none=True)
            updates += 1

            rec = {
                "update": updates,
                "attempts": attempts,
                "skipped": skipped,
                "qid": qid,
                "lr": round(cur_lr, 8),
                "mean_reward": round(sum(r["reward"] for r in rdicts) / len(rdicts), 4),
                "mean_em": round(sum(r["em"] for r in rdicts) / len(rdicts), 4),
                "mean_f1": round(sum(r["f1"] for r in rdicts) / len(rdicts), 4),
                "abstentions": sum(int(r.get("abstained", False)) for r in rdicts),
                "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
                "gnorm": round(float(gnorm), 4),
                "step_sec": round(time.monotonic() - t_step, 1),
                "seconds": round(time.monotonic() - t_rl, 1),
            }
            log_rows.append(rec)
            print(json.dumps({"stage": "dr_grpo", **rec}), flush=True)
            if updates % 5 == 0 or updates == cfg["rl_max_updates"]:
                write_json(out_dir / "rl_log.json", log_rows)
            if updates % cfg["save_every"] == 0 or updates == cfg["rl_max_updates"]:
                ckpt = out_dir / f"stage2_drgrpo_step_{updates:03d}"
                model.save_pretrained(str(ckpt), selected_adapters=["policy"])
                sub = ckpt / "policy"
                if sub.is_dir():
                    for f in sub.iterdir():
                        f.replace(ckpt / f.name)
                    sub.rmdir()
                print(json.dumps({"stage": "saved_ckpt", "path": str(ckpt), "update": updates}), flush=True)

        after_hash = lora_hash(model, "policy")
        assert after_hash != before_hash, "Policy LoRA weights did not change during RL"
        write_json(
            out_dir / "rl_summary.json",
            {
                "updates": updates,
                "attempts": attempts,
                "skipped": skipped,
                "before_hash": before_hash,
                "after_hash": after_hash,
                "train_seconds": round(time.monotonic() - t_rl, 1),
                "max_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            },
        )
        del dense, reranker, env, rl_opt, train_init_packs, pool_data, cropped_train
        gc.collect()
        torch.cuda.empty_cache()

    # Locked 256-question dev evaluation of Stage 1 baseline + all saved Stage 2 checkpoints
    dev_data = json.loads((data_dir / "locked_256_dev_data.json").read_text())
    dev_rows = dev_data["dev"]
    assert len(dev_rows) == 256, f"Expected 256 locked dev questions, got {len(dev_rows)}"
    truths_by_id = {r["id"]: r for r in dev_rows}
    control_ids = set(dev_data.get("control_ids", []))

    print(json.dumps({"stage": "loading_dev_retrievers", "corpus_size": len(dev_data["corpus"]), "seconds": round(time.monotonic() - t0_all, 1)}), flush=True)
    cropped_dev = crop_corpus_passages(dev_data["corpus"], tok, cfg["passage_tokens"])
    dev_dense = DenseRetriever(cfg["dense_model_id"], [cropped_dev[d["title"]] for d in dev_data["corpus"]], device="cuda:0", batch_size=256)
    dev_reranker = CrossEncoderReranker(cfg["reranker_id"], cfg["reranker_revision"], device="cuda:0", batch_size=32)
    dev_env = HybridRerankEnvironment(
        dev_data["corpus"], cropped_dev, k=3, pool_k=20, dense_search_fn=dev_dense.search, rerank_score_fn=dev_reranker.score
    )
    initial_packs = {r["id"]: dev_env.retrieve_hybrid_rerank(r["question"], r["question"], initial=True) for r in dev_rows}
    print(json.dumps({"stage": "dev_retrievers_ready", "seconds": round(time.monotonic() - t0_all, 1)}), flush=True)

    def eval_checkpoint(adapter_path: Path | None, tag: str, *, use_existing_adapter: str | None = None) -> dict:
        if use_existing_adapter:
            model.set_adapter(use_existing_adapter)
        else:
            assert adapter_path is not None
            model.load_adapter(str(adapter_path), adapter_name=tag, is_trainable=False)
            model.set_adapter(tag)
        model.eval()
        model.config.use_cache = True
        rows: list[dict] = []
        t_ev = time.monotonic()
        for idx, truth in enumerate(dev_rows, 1):
            q = truth["question"]
            init_p = initial_packs[truth["id"]]
            retrieve = lambda sq, _q=q: dev_env.retrieve_hybrid_rerank(_q, sq, initial=False)
            traj, obs = rollout_upgraded(
                model,
                tok,
                q,
                init_p,
                retrieve,
                prompt_mode=cfg["prompt_mode"],
                max_context=cfg["max_context"],
                max_new_tokens=cfg["max_new_tokens"],
                max_observation_tokens=cfg["max_observation_tokens"],
                max_searches=cfg["max_searches"],
                graceful_stop=True,
                sample=False,
            )
            rows.append(score_episode(truth, traj, obs))
            if idx % 64 == 0 or idx == len(dev_rows):
                em_n = sum(r["em"] for r in rows)
                print(json.dumps({"stage": "dev_eval", "tag": tag, "done": idx, "em": f"{em_n}/{idx} ({100*em_n/idx:.2f}%)", "seconds": round(time.monotonic() - t_ev, 1)}), flush=True)

        if not use_existing_adapter:
            model.set_adapter("ref")
            model.delete_adapter(tag)
            gc.collect()
            torch.cuda.empty_cache()

        summary = summarize_arm(rows, [], truths_by_id, initial_packs, tok)
        summary["eval_seconds"] = round(time.monotonic() - t_ev, 1)
        write_json(out_dir / f"locked_dev_{tag}.json", {"summary": summary, "rows": rows})
        return {"summary": summary, "rows": rows}

    results: dict[str, dict] = {}
    results["stage1_sft_bf16"] = eval_checkpoint(None, "stage1_sft_bf16", use_existing_adapter="ref")

    ckpts = sorted(out_dir.glob("stage2_drgrpo_step_*"))
    for p in ckpts:
        results[p.name] = eval_checkpoint(p, p.name)

    stage2_keys = [k for k in results if k != "stage1_sft_bf16"]
    winner_s2 = max(stage2_keys, key=lambda k: (results[k]["summary"]["correct"], results[k]["summary"]["mean_f1"])) if stage2_keys else None
    if winner_s2:
        print(json.dumps({"stage": "winner_distractor_control", "winner": winner_s2}), flush=True)
        win_path = out_dir / winner_s2
        model.load_adapter(str(win_path), adapter_name="win_ctrl", is_trainable=False)
        model.set_adapter("win_ctrl")
        model.eval()
        model.config.use_cache = True
        win_by_id = {r["id"]: r for r in results[winner_s2]["rows"]}
        controls = []
        for truth in dev_rows:
            if truth["id"] not in control_ids:
                continue
            ep = win_by_id[truth["id"]]
            if ep["trajectory"]["queries"]:
                q = truth["question"]
                init_p = initial_packs[truth["id"]]
                retrieve = lambda sq, _q=q: dev_env.retrieve_hybrid_rerank(_q, sq, initial=False)

                def dist_obs_fn(tokenizer, real_docs, budget, _tid=truth["id"], _init=init_p):
                    real_ids = observation_ids(tokenizer, real_docs, budget)
                    q_key = real_docs[0]["title"] if real_docs else ""
                    excl = {d["title"] for d in real_docs} | {d["title"] for d in _init}
                    dist_docs = crop_passages(tokenizer, distractors(dev_env.corpus, _tid, q_key, excl, 3), cfg["passage_tokens"])
                    return matched_observation(tokenizer, dist_docs, real_ids)

                c_traj, c_obs = rollout_upgraded(
                    model, tok, q, init_p, retrieve,
                    prompt_mode=cfg["prompt_mode"], max_context=cfg["max_context"],
                    max_new_tokens=cfg["max_new_tokens"], max_observation_tokens=cfg["max_observation_tokens"],
                    max_searches=cfg["max_searches"], graceful_stop=True, sample=False,
                    observation_fn=dist_obs_fn,
                )
                controls.append(score_episode(truth, c_traj, c_obs))
            else:
                controls.append({**ep, "reused_no_search": True})
        model.set_adapter("ref")
        model.delete_adapter("win_ctrl")
        write_json(out_dir / f"locked_dev_{winner_s2}_controls.json", controls)
        results[winner_s2]["summary"] = summarize_arm(results[winner_s2]["rows"], controls, truths_by_id, initial_packs, tok)

    s1_rows = results["stage1_sft_bf16"]["rows"]
    paired_vs_s1 = {
        f"{k}_vs_stage1_bf16": paired_contrast(s1_rows, v["rows"])
        for k, v in results.items()
        if k != "stage1_sft_bf16"
    }

    report = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "cfg": cfg,
        "winner_stage2": winner_s2,
        "summaries": {k: v["summary"] for k, v in results.items()},
        "paired_vs_stage1_bf16": paired_vs_s1,
        "total_seconds": round(time.monotonic() - t0_all, 1),
    }
    write_json(out_dir / "stage2_locked_256_dev_eval.json", report)
    print(json.dumps({"stage": "complete", "winner": winner_s2, "em": results[winner_s2]["summary"]["correct"] if winner_s2 else None, "total_seconds": report["total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

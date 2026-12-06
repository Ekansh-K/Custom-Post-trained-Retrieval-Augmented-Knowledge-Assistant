"""Fresh unseen training rollout collector for <think>-RFT/STaR and difficulty-filtered RL pools.

Runs untouched Qwen3.5-9B (or an adapter) on fresh, unseen HotpotQA training questions under the
upgraded full-256 + hybrid-rerank + graceful-stop environment:
1. Greedy rollout on all N fresh training questions.
2. G=4 sampled rollouts on the first M questions to identify genuine mixed-reward RL groups
   (pass rate strictly between 0 and 1) and harvest verified <think>+<search>+<answer> traces.
"""
from __future__ import annotations

from collections import Counter
import json
import random
import time
from pathlib import Path

from posttrain.rl.env_upgrade import (
    HybridRerankEnvironment,
    crop_corpus_passages,
    rollout_upgraded,
    score_episode,
)
from posttrain.rl.upgraded_eval_runner import (
    CrossEncoderReranker,
    DenseRetriever,
    load_qwen35_policy,
    write_json,
)


def sample_turn_with_temp(model, tokenizer, history: list[int], max_new_tokens: int, *, sample: bool, temperature: float = 0.8, top_p: float = 0.95):
    """Sample one multi-turn action stopping on </search> or </answer>."""
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    class StopAction(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, len(history):], skip_special_tokens=True)
            low = text.lower()
            return torch.tensor(["</search>" in low or "</answer>" in low], device=input_ids.device)

    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        "eos_token_id": eos,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "use_cache": True,
    }
    if sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=0, repetition_penalty=1.0)
    config = GenerationConfig(**gen_kwargs)
    device = next(model.parameters()).device
    ids = torch.tensor([history], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=config,
            stopping_criteria=StoppingCriteriaList([StopAction()]),
        )
    sampled = output[0, len(history):].tolist()
    text = tokenizer.decode(sampled, skip_special_tokens=True)
    eos_ids = eos if isinstance(eos, list) else [eos]
    low = text.lower()
    reason = "tag" if "</search>" in low or "</answer>" in low else (
        "eos" if sampled and sampled[-1] in eos_ids else "length"
    )
    return sampled, text, reason


def collect_pool(cfg: dict, data: dict, output_dir: str, *, model=None, tok=None, env=None, turn_fn=None) -> dict:
    """Run greedy + G-sample rollout collection on fresh unseen training questions."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    max_seconds = cfg.get("max_seconds", 14400)
    train_rows = data["train"]
    passage_tokens = cfg["passage_tokens"]
    k = cfg.get("k", 3)
    prompt_mode = cfg.get("prompt_mode", "explicit_think_2shot")
    g_samples = int(cfg.get("group_size", 4))
    n_sampled_questions = min(int(cfg.get("sampled_questions", 256)), len(train_rows))
    sample_failures_first = bool(cfg.get("sample_failures_first", False))
    temperature = float(cfg.get("temperature", 0.8))
    top_p = float(cfg.get("top_p", 0.95))

    def check_budget():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("Collector time cap reached")

    write_json(
        root / "manifest.json",
        {
            "experiment": cfg["experiment"],
            "config": cfg,
            "train_count": len(train_rows),
            "sampled_questions": n_sampled_questions,
            "group_size": g_samples,
            "corpus_count": len(data["corpus"]),
            "training_updates": 0,
            "reserved_questions_scored": False,
        },
    )

    if tok is None or model is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            cfg["model"]["model_id"], revision=cfg["model"]["revision"], trust_remote_code=False
        )
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        cropped_list = [cropped[d["title"]] for d in data["corpus"]]
        print(json.dumps({"stage": "encoding_dense_corpus", "docs": len(cropped_list), "seconds": 0.0}), flush=True)
        dense = DenseRetriever(
            cfg["dense_model_id"],
            cropped_list,
            device="cuda:0",
            batch_size=cfg.get("dense_batch_size", 128),
            max_length=passage_tokens,
        )
        reranker = CrossEncoderReranker(
            cfg["reranker"]["model_id"],
            cfg["reranker"].get("revision"),
            device="cuda:0",
            batch_size=cfg.get("reranker_batch_size", 8),
            max_length=cfg.get("reranker_max_length", 512),
        )
        env = HybridRerankEnvironment(
            data["corpus"],
            cropped,
            k=k,
            pool_k=cfg.get("pool_k", 20),
            bm25_pool_k=cfg.get("bm25_pool_k", 60),
            dense_pool_k=cfg.get("dense_pool_k", 60),
            dense_search_fn=dense.search,
            rerank_score_fn=reranker.score,
        )
        model, tok, load_info = load_qwen35_policy(cfg, adapter_dir=None)
        write_json(root / "model_loading.json", load_info)
        print(json.dumps({"stage": "models_ready", "seconds": round(time.monotonic() - started, 1)}), flush=True)
    else:
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        if env is None:
            env = HybridRerankEnvironment(data["corpus"], cropped, k=k, pool_k=cfg.get("pool_k", 20))

    def _turn(m, t, hist, max_new, sample=False):
        if turn_fn is not None:
            return turn_fn(m, t, hist, max_new, sample=sample)
        return sample_turn_with_temp(m, t, hist, max_new, sample=sample, temperature=temperature, top_p=top_p)

    # 1. Greedy pass across all fresh training questions
    greedy_rows: list[dict] = []
    initial_packs: dict[str, list[dict]] = {}
    t_g = time.monotonic()
    for idx, truth in enumerate(train_rows, start=1):
        check_budget()
        q = truth["question"]
        initial = env.retrieve_hybrid_rerank(q, q, initial=True)
        initial_packs[truth["id"]] = initial
        retrieve = lambda sq, _q=q: env.retrieve_hybrid_rerank(_q, sq, initial=False)
        traj, obs = rollout_upgraded(
            model,
            tok,
            q,
            initial,
            retrieve,
            prompt_mode=prompt_mode,
            max_context=cfg["max_context"],
            max_new_tokens=cfg["max_new_tokens"],
            max_observation_tokens=cfg["max_observation_tokens"],
            max_searches=cfg.get("max_searches", 2),
            graceful_stop=True,
            sample=False,
            turn_fn=_turn,
        )
        greedy_rows.append(score_episode(truth, traj, obs))
        if idx % 16 == 0 or idx == len(train_rows):
            write_json(root / "greedy_train.json", greedy_rows)
            em_so_far = sum(r["em"] for r in greedy_rows)
            print(
                json.dumps(
                    {
                        "stage": "greedy_train",
                        "done": idx,
                        "total": len(train_rows),
                        "em": f"{em_so_far}/{idx} ({100*em_so_far/idx:.1f}%)",
                        "seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    # 2. G-sample pass on first n_sampled_questions to build difficulty-filtered RL pool + extra RFT traces
    import torch

    sampled_groups: list[dict] = []
    rl_mixed_em_ids: list[str] = []
    rl_mixed_f1_ids: list[str] = []
    rft_verified: dict[str, dict] = {}
    for r in greedy_rows:
        if r["em"] == 1:
            rft_verified[r["id"]] = {"source": "greedy", "episode": r}

    if sample_failures_first:
        greedy_by_id = {r["id"]: r for r in greedy_rows}
        failed_rows = [row for row in train_rows if greedy_by_id[row["id"]]["em"] == 0]
        passed_rows = [row for row in train_rows if greedy_by_id[row["id"]]["em"] == 1]
        sample_targets = (failed_rows + passed_rows)[:n_sampled_questions]
    else:
        sample_targets = train_rows[:n_sampled_questions]

    for idx, truth in enumerate(sample_targets, start=1):
        check_budget()
        q = truth["question"]
        initial = initial_packs[truth["id"]]
        retrieve = lambda sq, _q=q: env.retrieve_hybrid_rerank(_q, sq, initial=False)
        episodes = []
        for s_idx in range(g_samples):
            seed = int(cfg.get("seed", 42)) * 10000 + idx * 16 + s_idx
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            traj, obs = rollout_upgraded(
                model,
                tok,
                q,
                initial,
                retrieve,
                prompt_mode=prompt_mode,
                max_context=cfg["max_context"],
                max_new_tokens=cfg["max_new_tokens"],
                max_observation_tokens=cfg["max_observation_tokens"],
                max_searches=cfg.get("max_searches", 2),
                graceful_stop=True,
                sample=True,
                turn_fn=_turn,
            )
            ep = score_episode(truth, traj, obs)
            ep["sample_seed"] = seed
            episodes.append(ep)
            # Prefer a searched EM=1 trajectory if greedy didn't already capture one, or if greedy failed
            if ep["em"] == 1:
                cur = rft_verified.get(truth["id"])
                if cur is None or (not cur["episode"]["trajectory"]["queries"] and ep["trajectory"]["queries"]):
                    rft_verified[truth["id"]] = {"source": f"sample_{s_idx}", "episode": ep}

        ems = [e["em"] for e in episodes]
        f1s = [round(e["f1"], 4) for e in episodes]
        mixed_em = len(set(ems)) > 1
        mixed_f1 = len(set(f1s)) > 1
        if mixed_em:
            rl_mixed_em_ids.append(truth["id"])
        if mixed_f1:
            rl_mixed_f1_ids.append(truth["id"])
        sampled_groups.append(
            {
                "id": truth["id"],
                "question": q,
                "gold": truth["answer"],
                "ems": ems,
                "f1s": f1s,
                "pass_rate": sum(ems) / len(ems),
                "mixed_em": mixed_em,
                "mixed_f1": mixed_f1,
                "episodes": episodes,
            }
        )
        if idx % 16 == 0 or idx == n_sampled_questions:
            write_json(root / "sampled_groups.json", sampled_groups)
            print(
                json.dumps(
                    {
                        "stage": "sampled_groups",
                        "done": idx,
                        "total": n_sampled_questions,
                        "mixed_em_groups": len(rl_mixed_em_ids),
                        "mixed_f1_groups": len(rl_mixed_f1_ids),
                        "rft_verified_total": len(rft_verified),
                        "seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    # Save compact RFT verified dataset and RL pool summary
    rft_list = list(rft_verified.values())
    write_json(root / "rft_verified_traces.json", rft_list)
    pass_hist = Counter(int(sum(g["ems"])) for g in sampled_groups)
    summary = {
        "experiment": cfg["experiment"],
        "train_questions": len(train_rows),
        "greedy_em": sum(r["em"] for r in greedy_rows),
        "greedy_mean_f1": sum(r["f1"] for r in greedy_rows) / len(greedy_rows) if greedy_rows else 0.0,
        "greedy_stops": dict(Counter(r["trajectory"]["stop_reason"] for r in greedy_rows)),
        "sampled_questions": len(sampled_groups),
        "group_size": g_samples,
        "pass_count_histogram": {str(k): v for k, v in sorted(pass_hist.items())},
        "mixed_em_groups": len(rl_mixed_em_ids),
        "mixed_f1_groups": len(rl_mixed_f1_ids),
        "rl_mixed_em_ids": rl_mixed_em_ids,
        "rl_mixed_f1_ids": rl_mixed_f1_ids,
        "rft_verified_unique_questions": len(rft_list),
        "rft_with_search": sum(bool(x["episode"]["trajectory"]["queries"]) for x in rft_list),
        "total_seconds": round(time.monotonic() - started, 2),
        "completed": True,
    }
    write_json(root / "completed.json", summary)
    print(json.dumps({"stage": "complete", "summary": {k: v for k, v in summary.items() if not k.endswith("_ids")}}, indent=2), flush=True)
    return summary

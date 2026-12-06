"""Single-model adapter-gated search-to-answer and top-k scaling evaluation on frozen 256-dev benchmark.

Tests two complementary hypotheses in one zero-training pass using a single Qwen3.5-9B + LoRA model:
1. Retrieval context scaling (k=5 vs k=3 reranked 256-token passages) on frozen ordinary-SFT128.
2. Adapter-gated specialization: disable the LoRA adapter during multi-hop <think>+<search>
   evidence gathering (capturing untouched 9B's 93.4% bridge-query coverage), then re-enable
   ordinary-SFT128 for concise final short-answer extraction over the gathered unique passages.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import time
from pathlib import Path

from posttrain.generate.run import _render_prompt, _text_tokenizer
from posttrain.rl.diagnose import oracle_pack, paired_contrast, support_visible
from posttrain.rl.env_upgrade import (
    HybridRerankEnvironment,
    crop_corpus_passages,
    rollout_upgraded,
    score_episode,
)
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import Trajectory, observation, sample_turn, search_prompt
from posttrain.rl.upgraded_eval_runner import (
    CrossEncoderReranker,
    DenseRetriever,
    load_qwen35_policy,
    summarize_arm,
    write_json,
)


def deduplicate_passages(initial: list[dict], retrieved: list[dict], *, max_passages: int = 8) -> list[dict]:
    """Keep unique passages in first-seen order up to max_passages."""
    seen: set[str] = set()
    out: list[dict] = []
    for p in [*initial, *retrieved]:
        t = p["title"]
        if t not in seen:
            seen.add(t)
            out.append(dict(p))
            if len(out) >= max_passages:
                break
    return out


def extract_answer_single_turn(
    model,
    tokenizer,
    question: str,
    passages: list[dict],
    *,
    max_context: int = 4096,
    max_new_tokens: int = 128,
    use_native_search_prompt: bool = True,
    turn_fn=None,
) -> Trajectory:
    """Extract concise final answer using the adapter's native prompt distribution (zero extra retrieval)."""
    from posttrain.rl.env_upgrade import SEARCH_LIMIT_NOTICE

    tok = _text_tokenizer(tokenizer)
    prompt_text = search_prompt(question, passages, search=use_native_search_prompt, concise_answer=False)
    rendered = _render_prompt(tokenizer, tok, prompt_text)
    prefix = tok.encode(rendered, add_special_tokens=False)
    if len(prefix) >= max_context:
        prefix = prefix[-(max_context - max_new_tokens):]
    traj = Trajectory(list(prefix), [0] * len(prefix))
    tfn = turn_fn or sample_turn

    for attempt in range(2):
        room = max_context - len(traj.input_ids)
        if room < 1:
            traj.stop_reason = "context_limit"
            return traj
        start = len(traj.input_ids)
        ids, text, reason = tfn(model, tok, traj.input_ids, min(room, max_new_tokens), sample=False)
        traj.append(ids, action=True)
        parsed = parse_model_turn(text)
        traj.turns.append({"start": start, "end": len(traj.input_ids), "text": text, "stop_reason": reason, "kind": parsed["kind"]})
        if reason == "length":
            traj.stop_reason = "completion_limit"
            return traj
        if parsed["kind"] == "malformed":
            traj.malformed = True
            traj.stop_reason = "malformed"
            return traj
        if parsed["kind"] == "answer":
            traj.final_answer = parsed["answer"] or ""
            traj.stop_reason = "answer" if attempt == 0 else "answer_after_limit"
            return traj
        # Model requested a search even after planner finished; append search-limit notice once and force answer.
        if attempt == 0:
            notice_ids = tok.encode(SEARCH_LIMIT_NOTICE, add_special_tokens=False)
            if len(traj.input_ids) + len(notice_ids) >= max_context:
                traj.stop_reason = "context_limit"
                return traj
            traj.append(notice_ids, action=False)
            continue
        traj.stop_reason = "search_limit"
        return traj
    return traj


def run_gated_experiment(cfg: dict, data: dict, output_dir: str, *, model=None, tok=None, env_k3=None, env_k5=None, turn_fn=None) -> dict:
    """Run k=5 scaling and adapter-gated search-to-answer ablations on the 256 dev split."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    max_seconds = cfg.get("max_seconds", 9000)
    dev_rows = data["dev"]
    truths_by_id = {r["id"]: r for r in dev_rows}
    passage_tokens = cfg["passage_tokens"]

    def check_budget():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("Gated experiment time cap reached")

    write_json(root / "manifest.json", {"experiment": cfg["experiment"], "config": cfg, "dev_count": len(dev_rows)})

    if model is None or tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"], trust_remote_code=False)
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        cropped_list = [cropped[d["title"]] for d in data["corpus"]]
        print(json.dumps({"stage": "encoding_dense", "docs": len(cropped_list), "seconds": 0.0}), flush=True)
        dense = DenseRetriever(cfg["dense_model_id"], cropped_list, device="cuda:0", batch_size=128, max_length=passage_tokens)
        reranker = CrossEncoderReranker(cfg["reranker"]["model_id"], cfg["reranker"].get("revision"), device="cuda:0", batch_size=cfg.get("reranker_batch_size", 16), max_length=512)
        env_k3 = HybridRerankEnvironment(
            data["corpus"], cropped, k=3, pool_k=20, bm25_pool_k=60, dense_pool_k=60, dense_search_fn=dense.search, rerank_score_fn=reranker.score
        )
        env_k5 = HybridRerankEnvironment(
            data["corpus"], cropped, k=5, pool_k=20, bm25_pool_k=60, dense_pool_k=60, dense_search_fn=dense.search, rerank_score_fn=reranker.score
        )
        # Share caches between k=3 and k=5 so dense + reranker scores are computed ONCE per query!
        env_k5.bm25_cache = env_k3.bm25_cache
        env_k5.hybrid_cache = env_k3.hybrid_cache
        env_k5.rerank_cache = env_k3.rerank_cache
        model, tok, info = load_qwen35_policy(cfg, adapter_dir=root / "input-adapter")
        write_json(root / "model_loading.json", info)
        print(json.dumps({"stage": "models_ready", "seconds": round(time.monotonic() - started, 1)}), flush=True)
    else:
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        if env_k3 is None:
            env_k3 = HybridRerankEnvironment(data["corpus"], cropped, k=3, pool_k=20)
        if env_k5 is None:
            env_k5 = HybridRerankEnvironment(data["corpus"], cropped, k=5, pool_k=20)

    def _enable_adapter(flag: bool):
        if hasattr(model, "enable_adapter_layers") and hasattr(model, "disable_adapter_layers"):
            if flag:
                model.enable_adapter_layers()
            else:
                model.disable_adapter_layers()

    results: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}

    # Arm 1: ordinary-SFT128 with k=5 reranked 256-token passages (optional)
    if cfg.get("run_k5", True):
        _enable_adapter(True)
        arm1_dir = root / "sft128_hybrid_rerank_k5"
        arm1_dir.mkdir(parents=True, exist_ok=True)
        rows_k5: list[dict] = []
        packs_k5: dict[str, list[dict]] = {}
        t0 = time.monotonic()
        for idx, truth in enumerate(dev_rows, 1):
            check_budget()
            q = truth["question"]
            initial = env_k5.retrieve_hybrid_rerank(q, q, initial=True)
            packs_k5[truth["id"]] = initial
            retrieve = lambda sq, _q=q: env_k5.retrieve_hybrid_rerank(_q, sq, initial=False)
            traj, obs = rollout_upgraded(
                model, tok, q, initial, retrieve,
                prompt_mode="production", max_context=cfg["max_context"], max_new_tokens=128,
                max_observation_tokens=1280, max_searches=2, graceful_stop=True, sample=False, turn_fn=turn_fn,
            )
            rows_k5.append(score_episode(truth, traj, obs))
            if idx % 16 == 0 or idx == len(dev_rows):
                write_json(arm1_dir / "natural.json", rows_k5)
                em = sum(r["em"] for r in rows_k5)
                print(json.dumps({"stage": "eval", "arm": "sft128_hybrid_rerank_k5", "done": idx, "total": len(dev_rows), "em_so_far": f"{em}/{idx} ({100*em/idx:.1f}%)", "seconds": round(time.monotonic() - started, 1)}), flush=True)
        results["sft128_hybrid_rerank_k5"] = rows_k5
        summaries["sft128_hybrid_rerank_k5"] = summarize_arm(rows_k5, [], truths_by_id, packs_k5, tok)
        summaries["sft128_hybrid_rerank_k5"]["arm_seconds"] = round(time.monotonic() - t0, 1)
        write_json(arm1_dir / "summary.json", summaries["sft128_hybrid_rerank_k5"])

    # Arm 2: Single-model adapter-gated (base <think> searches with k=3 -> ordinary-SFT128 extracts answer over all gathered unique passages)
    # Also saves Phase A (untouched base 9B `base_explicit_think_2shot`) at zero extra compute cost.
    arm2_dir = root / "gated_think_to_sft_k3"
    arm2_dir.mkdir(parents=True, exist_ok=True)
    b1_dir = root / "base_explicit_think_2shot"
    b1_dir.mkdir(parents=True, exist_ok=True)
    rows_gated: list[dict] = []
    rows_b1: list[dict] = []
    packs_k3: dict[str, list[dict]] = {}
    t1 = time.monotonic()
    for idx, truth in enumerate(dev_rows, 1):
        check_budget()
        q = truth["question"]
        initial = env_k3.retrieve_hybrid_rerank(q, q, initial=True)
        packs_k3[truth["id"]] = initial
        gathered_extra: list[dict] = []

        def retrieve_and_collect(sq, _q=q):
            docs = env_k3.retrieve_hybrid_rerank(_q, sq, initial=False)
            gathered_extra.extend(docs)
            return docs

        # Phase A: Base model (adapter disabled) performs <think> + multi-hop search
        _enable_adapter(False)
        plan_traj, obs = rollout_upgraded(
            model, tok, q, initial, retrieve_and_collect,
            prompt_mode="explicit_think_2shot", max_context=cfg["max_context"], max_new_tokens=256,
            max_observation_tokens=768, max_searches=2, graceful_stop=True, sample=False, turn_fn=turn_fn,
        )
        rows_b1.append(score_episode(truth, plan_traj, obs))

        # Phase B: Enable ordinary-SFT128 adapter for concise short-answer extraction over all gathered passages
        _enable_adapter(True)
        all_passages = deduplicate_passages(initial, gathered_extra, max_passages=9)
        ans_traj = extract_answer_single_turn(
            model, tok, q, all_passages,
            max_context=cfg["max_context"], max_new_tokens=128, use_native_search_prompt=True, turn_fn=turn_fn,
        )
        # Fallback to planner_answer only if extractor failed to emit an answer
        final_ans = ans_traj.final_answer if ans_traj.final_answer else (plan_traj.final_answer or "")
        # Preserve search metadata from planner + final answer from SFT extractor
        merged_traj = Trajectory(
            input_ids=ans_traj.input_ids,
            action_mask=ans_traj.action_mask,
            turns=plan_traj.turns + ans_traj.turns,
            queries=plan_traj.queries,
            retrieved_titles=plan_traj.retrieved_titles,
            final_answer=final_ans,
            malformed=ans_traj.malformed,
            stop_reason=ans_traj.stop_reason,
        )
        ep = score_episode(truth, merged_traj, obs)
        ep["planner_answer"] = plan_traj.final_answer
        ep["gathered_titles"] = [p["title"] for p in all_passages]
        rows_gated.append(ep)

        if idx % 16 == 0 or idx == len(dev_rows):
            write_json(arm2_dir / "natural.json", rows_gated)
            write_json(b1_dir / "natural.json", rows_b1)
            em = sum(r["em"] for r in rows_gated)
            em_b1 = sum(r["em"] for r in rows_b1)
            print(json.dumps({"stage": "eval", "arm": "gated_think_to_sft_k3", "done": idx, "total": len(dev_rows), "em_so_far": f"{em}/{idx} ({100*em/idx:.1f}%)", "b1_em_so_far": f"{em_b1}/{idx} ({100*em_b1/idx:.1f}%)", "seconds": round(time.monotonic() - started, 1)}), flush=True)
    results["base_explicit_think_2shot"] = rows_b1
    summaries["base_explicit_think_2shot"] = summarize_arm(rows_b1, [], truths_by_id, packs_k3, tok)
    write_json(b1_dir / "summary.json", summaries["base_explicit_think_2shot"])
    results["gated_think_to_sft_k3"] = rows_gated
    summaries["gated_think_to_sft_k3"] = summarize_arm(rows_gated, [], truths_by_id, packs_k3, tok)
    summaries["gated_think_to_sft_k3"]["arm_seconds"] = round(time.monotonic() - t1, 1)
    write_json(arm2_dir / "summary.json", summaries["gated_think_to_sft_k3"])

    pairwise = {
        "gated_think_to_sft_k3_minus_base_explicit_think_2shot": paired_contrast(
            results["base_explicit_think_2shot"], results["gated_think_to_sft_k3"]
        )
    }
    if "sft128_hybrid_rerank_k5" in results:
        pairwise["gated_think_to_sft_k3_minus_sft128_hybrid_rerank_k5"] = paired_contrast(
            results["sft128_hybrid_rerank_k5"], results["gated_think_to_sft_k3"]
        )
    final = {
        "experiment": cfg["experiment"],
        "arms": summaries,
        "pairwise": pairwise,
        "total_seconds": round(time.monotonic() - started, 1),
        "completed": True,
    }
    write_json(root / "completed.json", final)
    print(json.dumps({"stage": "complete", "summary": {k: {"em": f"{v['correct']}/{v['n']} ({100*v['em']:.2f}%)", "f1": round(v["mean_f1"], 4)} for k, v in summaries.items()}, "seconds": round(time.monotonic() - started, 1)}), flush=True)
    return final

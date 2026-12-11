"""Unified GPU evaluation runner for upgraded RAG environment and think-search ablations.

Supports:
- Full 256-token passage cropping (eliminating 96-token truncation).
- Graceful final-answer turn on search_limit instead of empty-string abort.
- Hybrid retrieval (BM25 + BAAI/bge-small-en-v1.5 RRF top-20) + BAAI/bge-reranker-v2-m3 top-3.
- Matched-length distractor controls for causal evidence measurement.
- Production, concise_zero_think, and explicit_think_2shot prompt modes.
"""
from __future__ import annotations

from collections import Counter
import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

from posttrain.eval.metrics import exact_match, token_f1
from posttrain.rl.diagnose import crop_passages, distractors, matched_observation, oracle_pack, paired_contrast, support_visible
from posttrain.rl.env_upgrade import (
    HybridRerankEnvironment,
    crop_corpus_passages,
    fingerprint,
    rollout_upgraded,
    score_episode,
)
from posttrain.rl.trajectory import observation, observation_ids

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sanitize_loading_info(info: dict) -> dict:
    return {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}


class DenseRetriever:
    """FP16 dense retriever using BAAI/bge-small-en-v1.5 over cropped corpus passages."""

    def __init__(self, model_id: str, docs: list[dict], *, device: str = "cuda:0", batch_size: int = 128, max_length: int = 256):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.max_length = max_length
        self.titles = [d["title"] for d in docs]
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(model_id, dtype=torch.float16, trust_remote_code=False)
        self.model.to(device).requires_grad_(False).eval()

        texts = [f"{d['title']}\n{d['text']}" for d in docs]
        chunks = []
        t0 = time.monotonic()
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.tok(
                    texts[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                out = self.model(**{k: v.to(device) for k, v in batch.items()})
                emb = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1).half()
                chunks.append(emb)
        self.doc_embs = torch.cat(chunks, dim=0)
        self.encode_seconds = time.monotonic() - t0
        self.cache: dict[str, list[str]] = {}

    def search(self, query: str, top_k: int) -> list[str]:
        import torch
        import torch.nn.functional as F

        key = f"{top_k}::{query}"
        if key in self.cache:
            return list(self.cache[key])
        with torch.no_grad():
            batch = self.tok(
                [BGE_QUERY_PREFIX + query],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            out = self.model(**{k: v.to(self.device) for k, v in batch.items()})
            q_emb = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1).half()
            scores = (q_emb @ self.doc_embs.T).squeeze(0).float()
            vals, idxs = torch.topk(scores, k=min(top_k, len(self.titles)))
            res = [self.titles[i] for i in idxs.cpu().tolist()]
        self.cache[key] = res
        return list(res)


def build_dense_retriever(cfg: dict, docs: list[dict], *, corpus: list[dict] | None = None):
    """Select the prepared Qdrant index or the original in-memory GPU retriever."""
    backend = cfg.get("dense_backend", "memory")
    if backend == "qdrant":
        from posttrain.retrieve.qdrant import QdrantDenseRetriever, load_artifact
        from posttrain.retrieve.snapshot import corpus_digest

        spec = cfg["qdrant"]
        manifest, _ = load_artifact(Path(spec["index_dir"]))
        recipe = manifest["embedding_recipe"]
        if (cfg["dense_model_id"] != recipe["model_id"]
                or cfg["passage_tokens"] != recipe["passage_tokens"]
                or cfg["model"]["model_id"] != recipe["crop_model_id"]
                or cfg["model"]["revision"] != recipe["crop_revision"]):
            raise ValueError("Evaluation configuration differs from the prepared embedding recipe")
        if corpus is None or corpus_digest(corpus) != manifest["source_corpus_sha256"]:
            raise ValueError("BM25 source corpus differs from the Qdrant snapshot")
        return QdrantDenseRetriever(spec, docs)
    if backend != "memory":
        raise ValueError(f"Unknown dense backend: {backend}")
    return DenseRetriever(cfg["dense_model_id"], docs, device="cuda:0",
                          batch_size=cfg.get("dense_batch_size", 128), max_length=cfg["passage_tokens"])


class CrossEncoderReranker:
    """FP16 cross-encoder reranker (BAAI/bge-reranker-v2-m3)."""

    def __init__(self, model_id: str, revision: str | None = None, *, device: str = "cuda:0", batch_size: int = 8, max_length: int = 512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        kwargs = {"trust_remote_code": False}
        if revision:
            kwargs["revision"] = revision
        self.tok = AutoTokenizer.from_pretrained(model_id, **kwargs)
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=torch.float16, output_loading_info=True, **kwargs
        )
        self.loading_info = sanitize_loading_info(info)
        self.model.to(device).requires_grad_(False).eval()

    def score(self, pairs: list[list[str]]) -> tuple[list[float], dict]:
        import torch

        t0 = time.monotonic()
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(pairs), self.batch_size):
                batch = self.tok(
                    pairs[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**{k: v.to(self.device) for k, v in batch.items()}, return_dict=True).logits
                vals = logits.reshape(-1).float()
                if not torch.isfinite(vals).all():
                    raise FloatingPointError("Nonfinite cross-encoder score")
                scores.extend(vals.cpu().tolist())
        return scores, {"ranker_seconds": time.monotonic() - t0}


def load_qwen35_policy(cfg: dict, adapter_dir: Path | None = None):
    """Load pinned Qwen3.5-9B FP16 across 2x T4 without CPU offload, optionally with frozen LoRA."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer, LogitsProcessor, Qwen3_5ForCausalLM

    class FiniteScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(dim=-1).all():
                raise FloatingPointError("Nonfinite Qwen3.5 generation scores")
            return scores

    spec = cfg["model"]
    tok = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"], trust_remote_code=False)
    conf = AutoConfig.from_pretrained(spec["model_id"], revision=spec["revision"], trust_remote_code=False)
    text_cfg = conf.text_config
    if text_cfg.model_type != "qwen3_5_text":
        raise ValueError(f"Unexpected model_type: {text_cfg.model_type}")

    n_gpu = torch.cuda.device_count()
    if n_gpu < 2:
        raise RuntimeError(f"Expected 2 GPUs for Qwen3.5-9B FP16, found {n_gpu}")
    max_mem = cfg.get("max_memory", {0: "10GiB", 1: "12GiB"})
    max_mem = {int(k): v for k, v in max_mem.items()}

    model, info = Qwen3_5ForCausalLM.from_pretrained(
        spec["model_id"],
        config=text_cfg,
        revision=spec["revision"],
        trust_remote_code=False,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory=max_mem,
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Incomplete Qwen3.5 loading: {sanitize_loading_info(info)}")
    if any(str(v) in ("cpu", "disk") for v in model.hf_device_map.values()):
        raise RuntimeError(f"CPU/disk offload forbidden: {model.hf_device_map}")

    if adapter_dir is not None:
        adapter_file = Path(adapter_dir) / "adapter_model.safetensors"
        expected_sha = cfg.get("adapter_file_sha256")
        if expected_sha and hashlib.sha256(adapter_file.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("Adapter file SHA256 mismatch")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)

    model.requires_grad_(False)
    model.eval()
    orig_gen = model.generate

    def checked_generate(*args, **kwargs):
        kwargs["logits_processor"] = [*kwargs.get("logits_processor", []), FiniteScores()]
        return orig_gen(*args, **kwargs)

    model.generate = checked_generate
    return model, tok, sanitize_loading_info(info)


def summarize_arm(rows: list[dict], controls: list[dict], truths_by_id: dict[str, dict], packs: dict[str, list[dict]], tok) -> dict:
    """Compute exact EM, F1, stop reasons, search stats, support visibility, and distractor contrasts."""
    n = len(rows)
    em_sum = sum(r["em"] for r in rows)
    f1_sum = sum(r["f1"] for r in rows)
    stops = Counter(r["trajectory"]["stop_reason"] for r in rows)
    searched = sum(bool(r["trajectory"]["queries"]) for r in rows)
    calls = sum(len(r["trajectory"]["queries"]) for r in rows)
    second = sum(len(r["trajectory"]["queries"]) > 1 for r in rows)
    action_tokens = sum(sum(r["trajectory"]["action_mask"]) for r in rows)
    context_tokens = sum(len(r["trajectory"]["input_ids"]) - sum(r["trajectory"]["action_mask"]) for r in rows)

    vis_init = 0
    vis_final = 0
    eligible = 0
    gold_title_both_init = 0
    gold_title_both_final = 0
    for r in rows:
        truth = truths_by_id[r["id"]]
        init = packs[r["id"]]
        gold_titles = set(truth["gold_titles"])
        init_titles = {p["title"] for p in init}
        final_titles = init_titles | set(r["trajectory"].get("retrieved_titles", []))
        if gold_titles.issubset(init_titles):
            gold_title_both_init += 1
        if gold_titles.issubset(final_titles):
            gold_title_both_final += 1
        if oracle_pack(truth) is not None:
            eligible += 1
            if support_visible(truth, init, [], tok):
                vis_init += 1
            if support_visible(truth, init, r["observations"], tok):
                vis_final += 1

    # Reasoning character count outside <search>/<answer> tags
    import re
    reasoning_eps = 0
    for r in rows:
        txt = " ".join(t["text"] for t in r["trajectory"]["turns"])
        stripped = re.sub(r"<(search|answer)>.*?</\1>", "", txt, flags=re.S | re.I).strip()
        if len(stripped) > 5:
            reasoning_eps += 1

    summary = {
        "n": n,
        "correct": em_sum,
        "em": em_sum / n if n else 0.0,
        "mean_f1": f1_sum / n if n else 0.0,
        "searched_questions": searched,
        "search_calls": calls,
        "second_search_questions": second,
        "stop_reasons": dict(stops),
        "action_tokens": action_tokens,
        "context_tokens": context_tokens,
        "mean_action_tokens": action_tokens / n if n else 0.0,
        "reasoning_episodes": reasoning_eps,
        "gold_both_titles_init": gold_title_both_init,
        "gold_both_titles_final": gold_title_both_final,
        "coverage_eligible": eligible,
        "support_visible_init": vis_init,
        "support_visible_final": vis_final,
    }
    if controls:
        by_id = {r["id"]: r for r in rows}
        real = [by_id[c["id"]] for c in controls]
        searched_idx = [i for i, r in enumerate(real) if r["trajectory"]["queries"]]
        summary["evidence_control_n"] = len(controls)
        summary["evidence_control_searched_n"] = len(searched_idx)
        summary["real_minus_distractor"] = paired_contrast(controls, real)
        if searched_idx:
            summary["real_minus_distractor_searched"] = paired_contrast(
                [controls[i] for i in searched_idx], [real[i] for i in searched_idx]
            )
    return summary


def run_experiment(cfg: dict, data: dict, output_dir: str, *, model=None, tok=None, env=None, turn_fn=None) -> dict:
    """Execute multi-arm evaluation on the frozen 256-question dev split."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    max_seconds = cfg.get("max_seconds", 9000)

    def check_budget():
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("Experiment internal time cap reached")

    dev_rows = data["dev"]
    truths_by_id = {r["id"]: r for r in dev_rows}
    control_ids = set(data.get("control_ids", []))
    passage_tokens = cfg["passage_tokens"]
    k = cfg.get("k", 3)

    write_json(
        root / "manifest.json",
        {
            "experiment": cfg["experiment"],
            "config": cfg,
            "dev_count": len(dev_rows),
            "corpus_count": len(data["corpus"]),
            "training_updates": 0,
            "reserved_questions_scored": False,
        },
    )

    if tok is None or model is None:
        print(json.dumps({"stage": "loading_models", "seconds": 0.0}), flush=True)
        # Load retrievers first only if any arm uses hybrid_rerank
        uses_hybrid = any(arm["retrieval"] == "hybrid_rerank" for arm in cfg["arms"])
        dense_fn = None
        rerank_fn = None
        adapter_dir = (root / "input-adapter") if cfg.get("use_adapter", False) else None

        # First load tokenizer alone to crop corpus consistently
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            cfg["model"]["model_id"], revision=cfg["model"]["revision"], trust_remote_code=False
        )
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        cropped_list = [cropped[d["title"]] for d in data["corpus"]]

        if uses_hybrid:
            print(json.dumps({"stage": "encoding_dense_corpus", "docs": len(cropped_list), "seconds": time.monotonic() - started}), flush=True)
            dense = build_dense_retriever(cfg, cropped_list, corpus=data["corpus"])
            dense_fn = dense.search
            print(json.dumps({"stage": "dense_encoded", "encode_seconds": round(dense.encode_seconds, 2), "seconds": round(time.monotonic() - started, 2)}), flush=True)

            reranker = CrossEncoderReranker(
                cfg["reranker"]["model_id"],
                cfg["reranker"].get("revision"),
                device="cuda:0",
                batch_size=cfg.get("reranker_batch_size", 8),
                max_length=cfg.get("reranker_max_length", 512),
            )
            rerank_fn = reranker.score
            write_json(root / "reranker_loading.json", reranker.loading_info)

        env = HybridRerankEnvironment(
            data["corpus"],
            cropped,
            k=k,
            pool_k=cfg.get("pool_k", 20),
            bm25_pool_k=cfg.get("bm25_pool_k", 60),
            dense_pool_k=cfg.get("dense_pool_k", 60),
            dense_search_fn=dense_fn,
            rerank_score_fn=rerank_fn,
        )
        model, tok, load_info = load_qwen35_policy(cfg, adapter_dir=adapter_dir)
        write_json(root / "model_loading.json", load_info)
        print(json.dumps({"stage": "models_ready", "seconds": round(time.monotonic() - started, 2)}), flush=True)
    else:
        cropped = crop_corpus_passages(data["corpus"], tok, passage_tokens)
        if env is None:
            env = HybridRerankEnvironment(data["corpus"], cropped, k=k, pool_k=cfg.get("pool_k", 20))

    arm_rows: dict[str, list[dict]] = {}
    arm_summaries: dict[str, dict] = {}

    for arm in cfg["arms"]:
        name = arm["name"]
        retrieval_mode = arm["retrieval"]
        prompt_mode = arm["prompt_mode"]
        graceful_stop = bool(arm["graceful_stop"])
        run_controls = bool(arm.get("run_controls", False))
        arm_max_new = int(arm.get("max_new_tokens", cfg["max_new_tokens"]))

        arm_dir = root / name
        arm_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        controls: list[dict] = []
        packs: dict[str, list[dict]] = {}

        t_arm = time.monotonic()
        for idx, truth in enumerate(dev_rows, start=1):
            check_budget()
            q = truth["question"]
            if retrieval_mode == "bm25":
                initial = env.retrieve_bm25(q)
                retrieve = env.retrieve_bm25
            elif retrieval_mode == "hybrid_rerank":
                initial = env.retrieve_hybrid_rerank(q, q, initial=True)
                retrieve = lambda sq, _q=q: env.retrieve_hybrid_rerank(_q, sq, initial=False)
            else:
                raise ValueError(f"Unknown retrieval mode: {retrieval_mode}")
            packs[truth["id"]] = initial

            traj, obs = rollout_upgraded(
                model,
                tok,
                q,
                initial,
                retrieve,
                prompt_mode=prompt_mode,
                max_context=cfg["max_context"],
                max_new_tokens=arm_max_new,
                max_observation_tokens=cfg["max_observation_tokens"],
                max_searches=cfg.get("max_searches", 2),
                graceful_stop=graceful_stop,
                sample=False,
                turn_fn=turn_fn,
            )
            ep = score_episode(truth, traj, obs)
            rows.append(ep)

            if run_controls and truth["id"] in control_ids:
                if traj.queries:
                    # Matched-length distractor observation replacement
                    def dist_obs_fn(tokenizer, real_docs, budget, _tid=truth["id"], _init=initial):
                        real_ids = observation_ids(tokenizer, real_docs, budget)
                        # Use deterministic unrelated corpus documents
                        q_key = real_docs[0]["title"] if real_docs else ""
                        excl = {d["title"] for d in real_docs} | {d["title"] for d in _init}
                        dist_docs = crop_passages(
                            tokenizer, distractors(env.corpus, _tid, q_key, excl, k), passage_tokens
                        )
                        return matched_observation(tokenizer, dist_docs, real_ids)

                    c_traj, c_obs = rollout_upgraded(
                        model,
                        tok,
                        q,
                        initial,
                        retrieve,
                        prompt_mode=prompt_mode,
                        max_context=cfg["max_context"],
                        max_new_tokens=arm_max_new,
                        max_observation_tokens=cfg["max_observation_tokens"],
                        max_searches=cfg.get("max_searches", 2),
                        graceful_stop=graceful_stop,
                        sample=False,
                        turn_fn=turn_fn,
                        observation_fn=dist_obs_fn,
                    )
                    controls.append(score_episode(truth, c_traj, c_obs))
                else:
                    controls.append({**ep, "reused_no_search": True})

            if idx % 16 == 0 or idx == len(dev_rows):
                write_json(arm_dir / "natural.json", rows)
                if controls:
                    write_json(arm_dir / "controls.json", controls)
                cur_em = sum(r["em"] for r in rows)
                print(
                    json.dumps(
                        {
                            "stage": "eval",
                            "arm": name,
                            "done": idx,
                            "total": len(dev_rows),
                            "em_so_far": f"{cur_em}/{idx} ({100*cur_em/idx:.1f}%)",
                            "arm_seconds": round(time.monotonic() - t_arm, 1),
                            "total_seconds": round(time.monotonic() - started, 1),
                        }
                    ),
                    flush=True,
                )

        arm_rows[name] = rows
        arm_summaries[name] = summarize_arm(rows, controls, truths_by_id, packs, tok)
        arm_summaries[name]["arm_seconds"] = round(time.monotonic() - t_arm, 2)
        write_json(arm_dir / "summary.json", arm_summaries[name])

    # Pairwise contrasts between arms
    pairwise = {}
    arm_names = [a["name"] for a in cfg["arms"]]
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a, b = arm_names[i], arm_names[j]
            pairwise[f"{b}_minus_{a}"] = paired_contrast(arm_rows[a], arm_rows[b])

    final = {
        "experiment": cfg["experiment"],
        "arms": arm_summaries,
        "pairwise": pairwise,
        "total_seconds": round(time.monotonic() - started, 2),
        "completed": True,
    }
    write_json(root / "completed.json", final)
    print(json.dumps({"stage": "complete", "summary": {k: {"em": f"{v['correct']}/{v['n']} ({100*v['em']:.2f}%)", "f1": round(v["mean_f1"], 4), "stops": v["stop_reasons"]} for k, v in arm_summaries.items()}, "seconds": round(time.monotonic() - started, 1)}), flush=True)
    return final

"""Upgraded multi-hop RAG environment, graceful stopping, and concise think-search prompting.

Addresses four measured failure modes from the 256-question ordinary-SFT128 audit:
1. 96-token passage truncation (cut off 44.7% of gold HotpotQA paragraphs).
2. Hard search_limit aborts returning empty predictions (14/256 dev questions).
3. BM25-only retrieval without dense semantic recall or cross-encoder reranking.
4. Zero-reasoning SFT collapse (0/256 episodes emitted reasoning text outside tags).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Callable

from posttrain.eval.metrics import exact_match, token_f1
from posttrain.generate.run import _render_prompt, _text_tokenizer
from posttrain.retrieve.bm25 import Bm25Index
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import (
    CONCISE_ANSWER_REQUIREMENT,
    Trajectory,
    observation,
    observation_ids,
    sample_turn,
    search_prompt,
)

SEARCH_LIMIT_NOTICE = (
    "<information>\n"
    "Search limit reached. No more searches are available. "
    "Provide your final <answer>short answer</answer> now using the evidence above.\n"
    "</information>\n"
)

THINK_SEARCH_INSTRUCTION = (
    "Answer the question using the evidence. "
    "First write a brief <think>...</think> (1 to 3 short sentences) identifying what facts "
    "are already supported and what specific entity or fact is still missing. "
    "If a needed fact is missing, write <search>specific entity or topic</search> and wait for results "
    "(at most 2 searches). "
    "Once you have enough evidence, finish with <answer>short answer</answer>. "
    + CONCISE_ANSWER_REQUIREMENT
)

THINK_SEARCH_EXAMPLES = (
    "Example 1 (bridge search):\n"
    "Question: What year was the director of Inception born?\n"
    "Assistant:\n"
    "<think>The evidence says Inception was directed by Christopher Nolan, but does not state his birth year. "
    "I should search for Christopher Nolan.</think>\n"
    "<search>Christopher Nolan</search>\n"
    "<information>\nTitle: Christopher Nolan\nChristopher Edward Nolan (born 30 July 1970) is a filmmaker.\n</information>\n"
    "<think>The retrieved passage states Christopher Nolan was born on 30 July 1970.</think>\n"
    "<answer>1970</answer>\n\n"
    "Example 2 (direct answer):\n"
    "Question: Which river is longer, the Nile or the Thames?\n"
    "Assistant:\n"
    "<think>The evidence gives the Nile as 6,650 km and the Thames as 346 km, so the Nile is longer.</think>\n"
    "<answer>Nile</answer>\n\n"
)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def crop_corpus_passages(corpus: list[dict], tokenizer, passage_tokens: int) -> dict[str, dict]:
    """Deterministically crop each corpus document to at most `passage_tokens` tokens."""
    tok = _text_tokenizer(tokenizer)
    cropped: dict[str, dict] = {}
    for doc in corpus:
        title = doc["title"]
        if title in cropped:
            raise ValueError(f"Duplicate corpus title: {title}")
        ids = tok.encode(doc["text"], add_special_tokens=False)
        text = doc["text"] if len(ids) <= passage_tokens else tok.decode(
            ids[:passage_tokens], skip_special_tokens=True
        )
        cropped[title] = {"title": title, "text": text}
    return cropped


def rrf_fuse(
    ranked_lists: list[list[str]],
    order: dict[str, int],
    *,
    rrf_k: int = 60,
    top_n: int = 20,
) -> list[str]:
    """Reciprocal Rank Fusion with deterministic corpus-order tie breaking."""
    scores: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, title in enumerate(lst, start=1):
            scores[title] = scores.get(title, 0.0) + 1.0 / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], order.get(item[0], 10**9)))
    return [title for title, _ in ranked[:top_n]]


class HybridRerankEnvironment:
    """Retrieval environment supporting BM25-only and Hybrid (BM25 + Dense RRF) + Cross-Encoder Rerank."""

    def __init__(
        self,
        corpus: list[dict],
        cropped_docs: dict[str, dict],
        *,
        k: int = 3,
        pool_k: int = 20,
        bm25_pool_k: int = 60,
        dense_pool_k: int = 60,
        rrf_k: int = 60,
        dense_search_fn: Callable[[str, int], list[str]] | None = None,
        rerank_score_fn: Callable[[list[list[str]]], tuple[list[float], dict]] | None = None,
    ):
        self.corpus = [
            {"doc_id": doc.get("doc_id", doc["title"]), "title": doc["title"], "text": doc["text"]}
            for doc in corpus
        ]
        self.cropped_docs = cropped_docs
        if len({d["title"] for d in self.corpus}) != len(self.corpus):
            raise ValueError("Hybrid retrieval requires unique corpus titles")
        if set(cropped_docs) != {d["title"] for d in self.corpus}:
            raise ValueError("Cropped passages do not match the retrieval corpus")
        self.order = {doc["title"]: i for i, doc in enumerate(self.corpus)}
        self.index = Bm25Index(self.corpus)
        self.k = k
        self.pool_k = pool_k
        self.bm25_pool_k = bm25_pool_k
        self.dense_pool_k = dense_pool_k
        self.rrf_k = rrf_k
        self.dense_search_fn = dense_search_fn
        self.rerank_score_fn = rerank_score_fn
        self.bm25_cache: dict[str, list[str]] = {}
        self.hybrid_cache: dict[str, list[str]] = {}
        self.rerank_cache: dict[str, dict] = {}

    def bm25_titles(self, query: str, n: int) -> list[str]:
        need = max(n, self.bm25_pool_k, self.pool_k, self.k)
        cached = self.bm25_cache.get(query)
        if cached is None or len(cached) < need:
            scores = self.index.search(query, min(len(self.corpus), max(need, 100)))
            ordered = sorted(scores, key=lambda x: (-x[1], self.order[x[0]]))
            self.bm25_cache[query] = [title for title, _ in ordered[:need]]
        return self.bm25_cache[query][:n]

    def hybrid_pool(self, query: str) -> list[str]:
        if query in self.hybrid_cache:
            return list(self.hybrid_cache[query])
        bm25_top = self.bm25_titles(query, self.bm25_pool_k)
        if self.dense_search_fn is None:
            pool = bm25_top[: self.pool_k]
        else:
            dense_top = self.dense_search_fn(query, self.dense_pool_k)
            pool = rrf_fuse([bm25_top, dense_top], self.order, rrf_k=self.rrf_k, top_n=self.pool_k)
        self.hybrid_cache[query] = pool
        return list(pool)

    def retrieve_bm25(self, query: str) -> list[dict]:
        return [dict(self.cropped_docs[t]) for t in self.bm25_titles(query, self.k)]

    def retrieve_hybrid_rerank(self, question: str, query: str, *, initial: bool = False) -> list[dict]:
        pool = self.hybrid_pool(query)
        if self.rerank_score_fn is None:
            return [dict(self.cropped_docs[t]) for t in pool[: self.k]]
        rank_q = question if initial else f"{question}\nSearch query: {query}"
        key = fingerprint([initial, question, query, pool])
        if key not in self.rerank_cache:
            pairs = [[rank_q, f"{self.cropped_docs[t]['title']} {self.cropped_docs[t]['text']}"] for t in pool]
            scores, meta = self.rerank_score_fn(pairs)
            if len(scores) != len(pool) or not all(math.isfinite(s) for s in scores):
                raise ValueError("Nonfinite or misaligned reranker scores")
            ordered_idx = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
            ordered_titles = [pool[i] for i in ordered_idx]
            self.rerank_cache[key] = {
                "question": question,
                "query": query,
                "initial": initial,
                "pool": pool,
                "scores": [float(s) for s in scores],
                "ordered_titles": ordered_titles,
                "chosen_titles": ordered_titles[: self.k],
                "ranker_seconds": float(meta.get("ranker_seconds", 0.0)),
            }
        rec = self.rerank_cache[key]
        titles = rec.get("ordered_titles", rec["chosen_titles"])[: self.k]
        return [dict(self.cropped_docs[t]) for t in titles]


def build_prompt(
    question: str,
    passages: list[dict],
    *,
    mode: str = "production",
) -> str:
    """Render user prompt for production, concise zero-think, or concise explicit-think modes."""
    if mode == "production":
        return search_prompt(question, passages, search=True, concise_answer=False)
    if mode == "concise_zero_think":
        return search_prompt(question, passages, search=True, concise_answer=True)
    if mode == "explicit_think_2shot":
        return (
            THINK_SEARCH_INSTRUCTION
            + "\n\n"
            + THINK_SEARCH_EXAMPLES
            + "Now answer the following question:\n"
            + observation(passages)
            + "\nQuestion: "
            + question
        )
    raise ValueError(f"Unknown prompt mode: {mode}")


def rollout_upgraded(
    model,
    tokenizer,
    question: str,
    passages: list[dict],
    retrieve: Callable[[str], list[dict]],
    *,
    prompt_mode: str = "production",
    max_context: int = 4096,
    max_new_tokens: int = 256,
    max_observation_tokens: int = 768,
    max_searches: int = 2,
    graceful_stop: bool = True,
    sample: bool = False,
    turn_fn=None,
    observation_fn=None,
) -> tuple[Trajectory, list[dict]]:
    """Multi-turn search rollout with optional graceful final-answer turn on search limit."""
    tok = _text_tokenizer(tokenizer)
    prompt_text = build_prompt(question, passages, mode=prompt_mode)
    rendered = _render_prompt(tokenizer, tok, prompt_text)
    prefix = tok.encode(rendered, add_special_tokens=False)
    if len(prefix) >= max_context:
        raise ValueError(f"Initial prompt ({len(prefix)} tokens) exceeds max_context ({max_context})")

    trajectory = Trajectory(list(prefix), [0] * len(prefix))
    observations: list[dict] = []
    turn_fn = turn_fn or sample_turn
    obs_fn = observation_fn or observation_ids
    graceful_used = False

    max_turns = max_searches + (2 if graceful_stop else 1)
    for _ in range(max_turns):
        room = max_context - len(trajectory.input_ids)
        if room < 1:
            trajectory.stop_reason = "context_limit"
            return trajectory, observations

        start = len(trajectory.input_ids)
        ids, text, reason = turn_fn(
            model, tok, trajectory.input_ids, min(room, max_new_tokens), sample=sample
        )
        if not ids:
            raise RuntimeError("Generation returned no sampled tokens")
        trajectory.append(ids, action=True)
        parsed = parse_model_turn(text)
        trajectory.turns.append(
            {
                "start": start,
                "end": len(trajectory.input_ids),
                "text": text,
                "stop_reason": reason,
                "kind": parsed["kind"],
            }
        )

        if reason == "length":
            trajectory.stop_reason = "completion_limit"
            return trajectory, observations
        if parsed["kind"] == "malformed":
            trajectory.malformed = True
            trajectory.stop_reason = "malformed"
            return trajectory, observations
        if parsed["kind"] == "answer":
            trajectory.final_answer = parsed["answer"] or ""
            trajectory.stop_reason = "answer_after_limit" if graceful_used else "answer"
            return trajectory, observations

        # Model requested a search
        if len(trajectory.queries) >= max_searches:
            if graceful_stop and not graceful_used:
                notice_ids = tok.encode(SEARCH_LIMIT_NOTICE, add_special_tokens=False)
                if len(trajectory.input_ids) + len(notice_ids) >= max_context:
                    trajectory.stop_reason = "context_limit"
                    return trajectory, observations
                trajectory.append(notice_ids, action=False)
                graceful_used = True
                continue
            trajectory.stop_reason = "search_limit"
            return trajectory, observations

        query = parsed["query"]
        trajectory.queries.append(query)
        docs = retrieve(query)
        trajectory.retrieved_titles.extend(d["title"] for d in docs)
        obs_ids = obs_fn(tok, docs, max_observation_tokens)
        if len(trajectory.input_ids) + len(obs_ids) >= max_context:
            trajectory.stop_reason = "context_limit"
            return trajectory, observations
        trajectory.append(obs_ids, action=False)
        observations.append(
            {
                "query": query,
                "used_titles": [d["title"] for d in docs],
                "used_ids": obs_ids,
            }
        )

    trajectory.stop_reason = "search_limit"
    return trajectory, observations


def score_episode(truth: dict, trajectory: Trajectory, observations: list[dict]) -> dict:
    """Compute official HotpotQA EM/F1 and structured episode record."""
    pred = trajectory.final_answer or ""
    gold = truth["answer"]
    return {
        "id": truth["id"],
        "gold": gold,
        "prediction": pred,
        "em": int(exact_match(pred, gold)),
        "f1": float(token_f1(pred, gold)),
        "trajectory": trajectory.to_dict(),
        "observations": observations,
    }

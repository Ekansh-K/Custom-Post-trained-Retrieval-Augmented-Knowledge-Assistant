"""Tests for upgraded RAG environment, graceful stopping, hybrid RRF, and explicit-think parsing."""
from __future__ import annotations

from posttrain.rl.env_upgrade import (
    HybridRerankEnvironment,
    SEARCH_LIMIT_NOTICE,
    build_prompt,
    crop_corpus_passages,
    rollout_upgraded,
    rrf_fuse,
    score_episode,
)
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import Trajectory


class DummyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self._vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2}
        self._inv = {0: "<pad>", 1: "<unk>", 2: "<eos>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in text.split(" "):
            if tok not in self._vocab:
                idx = len(self._vocab)
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._inv.get(i, "") for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        content = messages[0]["content"]
        suffix = "<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n"
        return f"USER:\n{content}\nASSISTANT:\n{suffix}"


def test_parse_model_turn_handles_explicit_think_blocks():
    search_turn = "<think>We need the birth year of Christopher Nolan.</think>\n<search>Christopher Nolan</search>"
    parsed = parse_model_turn(search_turn)
    assert parsed == {"kind": "search", "query": "Christopher Nolan", "answer": None}

    ans_turn = "<think>The evidence says 1970.</think>\n<answer>1970</answer>"
    parsed_ans = parse_model_turn(ans_turn)
    assert parsed_ans == {"kind": "answer", "query": None, "answer": "1970"}


def test_graceful_stop_recovers_answer_and_masks_notice_as_non_action():
    tok = DummyTokenizer()
    passages = [{"title": "Doc A", "text": "Some initial context"}]
    calls = []

    def retrieve(query: str):
        calls.append(query)
        return [{"title": f"Res {len(calls)}", "text": f"Evidence for {query}"}]

    scripted = [
        "<search>first query</search>",
        "<search>second query</search>",
        "<search>third query exceeds limit</search>",
        "<answer>Recovered Answer</answer>",
    ]
    step = {"i": 0}

    def turn_fn(model, tokenizer, history, max_new_tokens, sample=False):
        text = scripted[step["i"]]
        step["i"] += 1
        return tokenizer.encode(text, add_special_tokens=False), text, "tag"

    traj, obs = rollout_upgraded(
        None,
        tok,
        "What is the answer?",
        passages,
        retrieve,
        max_searches=2,
        graceful_stop=True,
        turn_fn=turn_fn,
    )
    assert traj.stop_reason == "answer_after_limit"
    assert traj.final_answer == "Recovered Answer"
    assert traj.queries == ["first query", "second query"]
    assert len(obs) == 2
    assert len(traj.turns) == 4
    # Verify action mask is 0 for prompt, observations, and SEARCH_LIMIT_NOTICE, and 1 for model turns.
    assert len(traj.input_ids) == len(traj.action_mask)
    notice_ids = tok.encode(SEARCH_LIMIT_NOTICE, add_special_tokens=False)
    t2_end = traj.turns[2]["end"]
    t3_start = traj.turns[3]["start"]
    assert traj.input_ids[t2_end:t3_start] == notice_ids
    assert all(m == 0 for m in traj.action_mask[t2_end:t3_start])
    assert all(m == 1 for m in traj.action_mask[t3_start:traj.turns[3]["end"]])


def test_hard_stop_when_graceful_disabled():
    tok = DummyTokenizer()
    passages = [{"title": "Doc A", "text": "Init"}]

    def retrieve(q):
        return [{"title": "Doc B", "text": "More"}]

    scripted = ["<search>q1</search>", "<search>q2</search>", "<search>q3</search>"]
    step = {"i": 0}

    def turn_fn(model, tokenizer, history, max_new_tokens, sample=False):
        text = scripted[step["i"]]
        step["i"] += 1
        return tokenizer.encode(text, add_special_tokens=False), text, "tag"

    traj, _ = rollout_upgraded(
        None, tok, "Q?", passages, retrieve, max_searches=2, graceful_stop=False, turn_fn=turn_fn
    )
    assert traj.stop_reason == "search_limit"
    assert traj.final_answer == ""


def test_rrf_fuse_and_hybrid_rerank_env():
    corpus = [
        {"title": "Alpha", "text": "alpha bridge entity mention"},
        {"title": "Beta", "text": "beta unrelated text"},
        {"title": "Gamma", "text": "gamma target answer sentence"},
    ]
    tok = DummyTokenizer()
    cropped = crop_corpus_passages(corpus, tok, passage_tokens=256)
    assert cropped["Gamma"]["text"] == "gamma target answer sentence"

    fused = rrf_fuse([["Alpha", "Beta"], ["Gamma", "Alpha"]], {"Alpha": 0, "Beta": 1, "Gamma": 2}, top_n=3)
    assert fused[0] == "Alpha"
    assert set(fused) == {"Alpha", "Beta", "Gamma"}

    def fake_dense(q, n):
        return ["Gamma", "Alpha", "Beta"][:n]

    def fake_rerank(pairs):
        scores = [10.0 if "Gamma" in p[1] else 1.0 for p in pairs]
        return scores, {"ranker_seconds": 0.01}

    env = HybridRerankEnvironment(
        corpus,
        cropped,
        k=2,
        pool_k=3,
        bm25_pool_k=3,
        dense_pool_k=3,
        dense_search_fn=fake_dense,
        rerank_score_fn=fake_rerank,
    )
    res = env.retrieve_hybrid_rerank("Who is gamma?", "alpha", initial=False)
    assert res[0]["title"] == "Gamma"
    assert len(res) == 2

    scored = score_episode({"id": "1", "answer": "Gamma"}, Trajectory([1], [0], final_answer="gamma"), [])
    assert scored["em"] == 1
    assert scored["f1"] == 1.0


def test_build_prompt_modes():
    p = [{"title": "T", "text": "Body"}]
    p_prod = build_prompt("Q?", p, mode="production")
    p_conc = build_prompt("Q?", p, mode="concise_zero_think")
    p_think = build_prompt("Q?", p, mode="explicit_think_2shot")
    assert "Question: Q?" in p_prod
    assert "shortest answer" in p_conc
    assert "<think>" in p_think and "Example 1" in p_think


def test_run_experiment_end_to_end_with_controls_and_pairwise(tmp_path):
    from posttrain.rl.upgraded_eval_runner import run_experiment

    tok = DummyTokenizer()
    corpus = [
        {"doc_id": "DocA", "title": "DocA", "text": "Alice directed MovieX in 2010."},
        {"doc_id": "DocB", "title": "DocB", "text": "Alice was born in 1980."},
        {"doc_id": "DocC", "title": "DocC", "text": "Unrelated filler text for distractor control."},
        {"doc_id": "DocD", "title": "DocD", "text": "More unrelated content about geology."},
        {"doc_id": "DocE", "title": "DocE", "text": "Another distinct distractor passage."},
    ]
    dev = [
        {
            "id": "q1",
            "question": "When was the director of MovieX born?",
            "answer": "1980",
            "gold_titles": ["DocA", "DocB"],
            "paragraphs": [
                {"title": "DocA", "sentences": ["Alice directed MovieX in 2010."]},
                {"title": "DocB", "sentences": ["Alice was born in 1980."]},
            ],
            "supporting_facts": [{"title": "DocA", "sent_id": 0}, {"title": "DocB", "sent_id": 0}],
        }
    ]
    data = {"dev": dev, "corpus": corpus, "control_ids": ["q1"]}

    def scripted_turn_fn(model, tokenizer, history, max_new_tokens, sample=False):
        decoded = tokenizer.decode(history, skip_special_tokens=True)
        if "Search limit reached" in decoded:
            text = "<answer>1980</answer>"
        elif decoded.count("<search>Alice</search>") < 3:
            text = "<think>Need Alice birth year.</think>\n<search>Alice</search>"
        else:
            text = "<answer>1980</answer>"
        return tokenizer.encode(text, add_special_tokens=False), text, "tag"

    cfg = {
        "experiment": "unit-test-upgrade",
        "passage_tokens": 64,
        "k": 2,
        "pool_k": 3,
        "max_context": 2048,
        "max_new_tokens": 64,
        "max_observation_tokens": 128,
        "max_searches": 2,
        "arms": [
            {"name": "hard", "retrieval": "bm25", "prompt_mode": "production", "graceful_stop": False, "run_controls": False},
            {"name": "graceful", "retrieval": "bm25", "prompt_mode": "explicit_think_2shot", "graceful_stop": True, "run_controls": True},
        ],
    }
    res = run_experiment(cfg, data, str(tmp_path / "out"), model=object(), tok=tok, turn_fn=scripted_turn_fn)
    assert res["completed"] is True
    assert res["arms"]["hard"]["correct"] == 0
    assert res["arms"]["hard"]["stop_reasons"] == {"search_limit": 1}
    assert res["arms"]["graceful"]["correct"] == 1
    assert res["arms"]["graceful"]["stop_reasons"] == {"answer_after_limit": 1}
    assert res["arms"]["graceful"]["reasoning_episodes"] == 1
    assert res["arms"]["graceful"]["evidence_control_n"] == 1
    assert "graceful_minus_hard" in res["pairwise"]


def test_collect_pool_identifies_mixed_rl_groups_and_rft_traces(tmp_path):
    from posttrain.rl.rft_pool_collector import collect_pool

    tok = DummyTokenizer()
    corpus = [
        {"doc_id": "DocA", "title": "DocA", "text": "Alice directed MovieX."},
        {"doc_id": "DocB", "title": "DocB", "text": "Alice was born in 1980."},
    ]
    train = [
        {"id": "t1", "question": "When was Alice born?", "answer": "1980", "gold_titles": ["DocB"], "paragraphs": [], "supporting_facts": []},
    ]
    calls = {"n": 0}

    def turn_fn(model, tokenizer, history, max_new_tokens, sample=False):
        calls["n"] += 1
        if not sample:
            text = "<think>Wrong guess.</think>\n<answer>1999</answer>"
        elif calls["n"] % 2 == 0:
            text = "<think>Alice born 1980.</think>\n<answer>1980</answer>"
        else:
            text = "<think>Wrong year.</think>\n<answer>1975</answer>"
        return tokenizer.encode(text, add_special_tokens=False), text, "tag"

    cfg = {
        "experiment": "unit-rft-pool",
        "passage_tokens": 64,
        "k": 2,
        "pool_k": 2,
        "max_context": 2048,
        "max_new_tokens": 64,
        "max_observation_tokens": 128,
        "max_searches": 2,
        "sampled_questions": 1,
        "group_size": 4,
    }
    summary = collect_pool(cfg, {"train": train, "corpus": corpus}, str(tmp_path / "out"), model=object(), tok=tok, turn_fn=turn_fn)
    assert summary["completed"] is True
    assert summary["mixed_em_groups"] == 1
    assert summary["rft_verified_unique_questions"] == 1


def test_gated_eval_runner_toggles_adapter_and_slices_k3_k5(tmp_path):
    from posttrain.rl.gated_eval_runner import run_gated_experiment

    tok = DummyTokenizer()
    corpus = [{"doc_id": f"Doc{i}", "title": f"Doc{i}", "text": f"Passage {i} text."} for i in range(6)]
    dev = [
        {
            "id": "g1",
            "question": "What is the answer?",
            "answer": "42",
            "gold_titles": ["Doc0", "Doc1"],
            "paragraphs": [
                {"title": "Doc0", "sentences": ["Passage 0 text."]},
                {"title": "Doc1", "sentences": ["Passage 1 text."]},
            ],
            "supporting_facts": [{"title": "Doc0", "sent_id": 0}],
        }
    ]

    class FakePeftModel:
        def __init__(self):
            self.enabled = True
            self.history = []

        def enable_adapter_layers(self):
            self.enabled = True
            self.history.append(True)

        def disable_adapter_layers(self):
            self.enabled = False
            self.history.append(False)

    fake_model = FakePeftModel()

    def turn_fn(model, tokenizer, history, max_new_tokens, sample=False):
        if not model.enabled:
            decoded = tokenizer.decode(history, skip_special_tokens=True)
            if "<search>Doc1</search>" not in decoded:
                text = "<think>Need Doc1.</think>\n<search>Doc1</search>"
            else:
                text = "<think>Found.</think>\n<answer>wrong_base</answer>"
        else:
            text = "<answer>42</answer>"
        return tokenizer.encode(text, add_special_tokens=False), text, "tag"

    cfg = {"experiment": "unit-gated", "passage_tokens": 64, "max_context": 2048}
    res = run_gated_experiment(cfg, {"dev": dev, "corpus": corpus}, str(tmp_path / "out"), model=fake_model, tok=tok, turn_fn=turn_fn)
    assert res["completed"] is True
    assert res["arms"]["sft128_hybrid_rerank_k5"]["correct"] == 1
    assert res["arms"]["gated_think_to_sft_k3"]["correct"] == 1
    assert False in fake_model.history and True in fake_model.history




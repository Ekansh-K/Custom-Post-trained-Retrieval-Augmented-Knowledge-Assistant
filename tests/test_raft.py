import random

from posttrain.data.hotpot import parse_example
from posttrain.sft.raft import (
    NO_EVIDENCE,
    build_raft_jsonl,
    format_cot_answer,
    gold_quotes,
    keep_gold,
    sample_pack,
    to_raft_row,
)
from posttrain.sft.dataset import to_rag_context_row
from tests.test_hotpot_parse import RAW


def test_keep_gold_is_deterministic():
    a = keep_gold("abc", 0.8)
    b = keep_gold("abc", 0.8)
    assert a is b
    assert keep_gold("abc", 0.0) is False
    assert keep_gold("abc", 1.0) is True


def test_gold_quotes_pull_fact_sentences():
    ex = parse_example(RAW)
    quotes = gold_quotes(ex)
    assert quotes == [("Ada Lovelace", "Ada wrote notes."), ("Note G", "Note G is famous.")]


def test_keep_gold_pack_has_gold_and_capped_distract():
    ex = parse_example(RAW)
    rng = random.Random(0)
    pack = sample_pack(ex, n_distract=1, p=1.0, rng=rng)
    titles = [p["title"] for p in pack["passages"]]
    assert pack["keep_gold"] is True
    assert "Ada Lovelace" in titles
    assert "Note G" in titles
    assert titles.count("Decoy") <= 1
    assert set(titles) <= {"Ada Lovelace", "Note G", "Decoy"}


def test_omit_gold_pack_has_no_gold_titles():
    ex = parse_example(RAW)
    rng = random.Random(0)
    pack = sample_pack(ex, n_distract=4, p=0.0, rng=rng)
    titles = {p["title"] for p in pack["passages"]}
    assert pack["keep_gold"] is False
    assert "Ada Lovelace" not in titles
    assert "Note G" not in titles
    assert titles == {"Decoy"}


def test_cot_uses_paper_markers():
    text = format_cot_answer(
        [("Ada Lovelace", "Ada wrote notes.")],
        "Ada",
    )
    assert "##begin_quote## Ada wrote notes. ##end_quote##" in text
    assert text.strip().endswith("##Answer: Ada")
    assert "##Reason:" in text


def test_omit_gold_row_does_not_quote_missing_passages():
    ex = parse_example(RAW)
    pack = sample_pack(ex, n_distract=4, p=0.0, rng=random.Random(0))
    row = to_raft_row(pack, lambda q, p: "user")
    text = row["messages"][1]["content"]
    assert text == NO_EVIDENCE
    assert "Ada wrote notes." not in text
    assert "##Answer: Ada" not in text


def test_build_raft_jsonl_skips_omit_gold_by_default(tmp_path):
    ex = parse_example(RAW)
    path = tmp_path / "raft.jsonl"
    stats = build_raft_jsonl(
        [ex],
        path,
        eval_ids=set(),
        n_distract=1,
        p=0.0,
        max_rows=10,
        seed=0,
        prompt_fn=lambda q, p: "user",
    )
    assert stats["n"] == 0
    assert stats["n_omit_gold"] == 0


def test_rag_context_row_matches_eval_prompt_and_short_answer():
    ex = parse_example(RAW)
    pack = sample_pack(ex, n_distract=1, p=1.0, rng=random.Random(0))
    row = to_rag_context_row(ex, pack["passages"])
    user = row["messages"][0]["content"]
    assert "Use only the passages" in user
    assert "##begin_quote##" not in user
    assert row["messages"][1]["content"] == "Ada"


def test_raft_row_user_has_passages_assistant_has_answer():
    ex = parse_example(RAW)
    pack = sample_pack(ex, n_distract=1, p=1.0, rng=random.Random(0))

    def prompt_fn(question, passages):
        return f"Q:{question} N:{len(passages)}"

    row = to_raft_row(pack, prompt_fn)
    assert row["id"] == "abc"
    assert row["messages"][0]["role"] == "user"
    assert "Q:Who wrote X?" in row["messages"][0]["content"]
    assert row["messages"][1]["role"] == "assistant"
    assert "##Answer: Ada" in row["messages"][1]["content"]

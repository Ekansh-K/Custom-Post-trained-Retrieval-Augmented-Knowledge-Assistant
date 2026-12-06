from posttrain.sft.dataset import build_sft_jsonl, to_rag_context_row, to_sft_row


def test_sft_row_is_qa_chat():
    row = to_sft_row({"id": "1", "question": "Who?", "answer": "Ada"})
    assert row["messages"][0]["role"] == "user"
    assert row["messages"][1]["content"] == "Ada"
    assert "passage" not in row["messages"][0]["content"].lower()


def test_rag_context_row_is_eval_prompt_plus_short_answer():
    row = to_rag_context_row(
        {"id": "1", "question": "Who?", "answer": "Ada"},
        [{"title": "Ada", "text": "Ada wrote notes."}],
    )
    user = row["messages"][0]["content"]
    assert "Use only the passages" in user
    assert "[1] Title: Ada" in user
    assert row["messages"][1]["content"] == "Ada"


def test_build_sft_jsonl_drops_eval_ids(tmp_path):
    examples = [
        {"id": "keep", "question": "Q1", "answer": "A1"},
        {"id": "drop", "question": "Q2", "answer": "A2"},
    ]
    path = tmp_path / "sft.jsonl"
    n = build_sft_jsonl(examples, path, eval_ids={"drop"})
    assert n == 1
    text = path.read_text(encoding="utf-8")
    assert "keep" in text
    assert "drop" not in text

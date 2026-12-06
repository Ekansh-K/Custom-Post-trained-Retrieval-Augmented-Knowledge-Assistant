from posttrain.eval.pass_at_k import gold_slice
from posttrain.rl.dataset import build_grpo_rows, to_grpo_row


def test_to_grpo_row_uses_rag_prompt():
    ex = {"id": "x", "question": "Who?", "answer": "Ada", "gold_titles": ["Ada"]}
    row = to_grpo_row(ex, [{"title": "Ada", "text": "Ada wrote notes."}], slice_name="all")
    assert row["answer"] == "Ada"
    assert row["id"] == "x"
    assert row["prompt"][0]["role"] == "user"
    assert "Use only the passages" in row["prompt"][0]["content"]
    assert "Who?" in row["prompt"][0]["content"]
    assert "##begin_quote##" not in row["prompt"][0]["content"]


def test_build_drops_zero_gold_and_caps():
    examples = [
        {"id": "a", "question": "Q1", "answer": "A1", "gold_titles": ["Ada", "Note G"]},
        {"id": "b", "question": "Q2", "answer": "A2", "gold_titles": ["Ada", "Note G"]},
        {"id": "c", "question": "Q3", "answer": "A3", "gold_titles": ["Ada", "Note G"]},
    ]
    retrieved = {
        "a": ["Ada", "Note G", "Decoy"],
        "b": ["Decoy"],
        "c": ["Ada", "Other"],
    }

    def passages_for(doc_ids):
        return [{"title": d, "text": d} for d in doc_ids]

    rows = build_grpo_rows(examples, retrieved, passages_for, k=10, max_rows=10)
    ids = [r["id"] for r in rows]
    assert "b" not in ids
    assert "a" in ids
    assert "c" in ids
    assert all(r["slice"] != "zero" for r in rows)
    assert gold_slice(["Decoy"], ["Ada", "Note G"], k=10) == "zero"
    assert gold_slice(["Ada", "Note G", "Decoy"], ["Ada", "Note G"], k=10) == "all"
    assert gold_slice(["Ada", "Other"], ["Ada", "Note G"], k=10) == "partial"
    rows_capped = build_grpo_rows(examples, retrieved, passages_for, k=10, max_rows=1)
    assert [r["id"] for r in rows_capped] == ["a"]

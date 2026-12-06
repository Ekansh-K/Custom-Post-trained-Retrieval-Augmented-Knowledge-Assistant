from posttrain.sft.rft import pick_kept_answer, to_rft_row


def test_pick_kept_prefers_exact_match():
    gold = "Ada Lovelace"
    kept = pick_kept_answer(["wrong", "the Ada Lovelace", "Ada Lovelace notes"], gold, min_f1=0.8)
    assert kept == "the Ada Lovelace"


def test_pick_kept_falls_back_to_high_f1():
    gold = "Ada Lovelace"
    kept = pick_kept_answer(["nope", "Ada"], gold, min_f1=0.5)
    assert kept == "Ada"
    assert pick_kept_answer(["nope"], gold, min_f1=0.8) is None


def test_rft_row_uses_eval_prompt():
    row = to_rft_row("Who?", [{"title": "Ada", "text": "notes"}], "Ada", "1")
    assert "Use only the passages" in row["messages"][0]["content"]
    assert row["messages"][1]["content"] == "Ada"

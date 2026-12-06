from posttrain.eval.pass_at_k import choose_prompt_batch, gold_slice, pass_at_g, summarize_pass_rows


def test_gold_slice_all_partial_zero():
    gold = ["Ada", "Note G"]
    assert gold_slice(["Ada", "Note G", "Decoy"], gold, k=10) == "all"
    assert gold_slice(["Ada", "Decoy"], gold, k=10) == "partial"
    assert gold_slice(["Decoy"], gold, k=10) == "zero"


def test_pass_at_g_any_normalized_match():
    assert pass_at_g(["the Ada", "wrong"], "Ada") == 1
    assert pass_at_g(["foo", "bar"], "Ada") == 0


def test_summarize_splits_and_delta():
    rows = [
        {"id": "a", "slice": "all", "greedy_em": 1, "pass_g": 1, "n_correct": 3},
        {"id": "b", "slice": "all", "greedy_em": 0, "pass_g": 1, "n_correct": 1},
        {"id": "c", "slice": "zero", "greedy_em": 0, "pass_g": 0, "n_correct": 0},
    ]
    out = summarize_pass_rows(rows, g=8)
    assert out["overall"]["n"] == 3
    assert abs(out["all"]["greedy_em"] - 0.5) < 1e-9
    assert abs(out["all"]["pass_at_g"] - 1.0) < 1e-9
    assert abs(out["all"]["delta"] - 0.5) < 1e-9
    assert out["zero"]["pass_at_g"] == 0.0


def test_choose_prompt_batch_uses_vram():
    assert choose_prompt_batch(16, 24.0) == 2
    assert choose_prompt_batch(16, 44.0) == 4
    assert choose_prompt_batch(8, 24.0) == 4

from posttrain.eval.metrics import (
    exact_match,
    normalize_answer,
    title_hit,
    title_recall,
    token_f1,
)


def test_em_ignores_articles():
    assert exact_match("The Ada", "ada") == 1


def test_f1_partial():
    assert token_f1("ada lovelace", "ada") > 0.5


def test_title_recall_at_2():
    gold = ["Ada Lovelace", "Note G"]
    got = ["Ada Lovelace", "Decoy", "Note G"]
    assert title_recall(got, gold, k=2) == 0.5
    assert title_recall(got, gold, k=3) == 1.0


def test_title_hit_at_k():
    gold = ["Ada Lovelace", "Note G"]
    got = ["Decoy", "Ada Lovelace", "Note G"]
    assert title_hit(got, gold, k=1) == 0
    assert title_hit(got, gold, k=2) == 1


def test_normalize_answer_strips_punct_and_space():
    assert normalize_answer("  The Ada,!") == "ada"


def test_paired_disagreement_and_bootstrap():
    from posttrain.eval.metrics import paired_bootstrap_delta, paired_disagreement

    a = [1, 1, 0, 0]
    b = [1, 0, 1, 0]
    d = paired_disagreement(a, b)
    assert d["a_only"] == 1
    assert d["b_only"] == 1
    assert d["both"] == 1
    assert d["neither"] == 1
    boot = paired_bootstrap_delta([0.0, 0.0, 1.0], [1.0, 0.0, 1.0], n_boot=200, seed=0)
    assert abs(boot["delta"] - (1 / 3)) < 1e-9
    assert boot["ci95_lo"] <= boot["delta"] <= boot["ci95_hi"]

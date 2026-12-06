from posttrain.retrieve.rerank import oracle_promote, order_by_scores, retrieval_pack


def test_oracle_promote_moves_gold_in_pool_first():
    ids = ["Decoy", "Ada Lovelace", "Noise", "Note G"]
    out = oracle_promote(ids, ["Note G", "Ada Lovelace"], k=3)
    assert out[0] == "Note G"
    assert out[1] == "Ada Lovelace"
    assert "Decoy" in out
    assert "Noise" not in out


def test_oracle_promote_cannot_invent_missing_gold():
    ids = ["Decoy", "Ada Lovelace"]
    out = oracle_promote(ids, ["Note G", "Ada Lovelace"], k=2)
    assert out == ["Ada Lovelace", "Decoy"]
    assert "Note G" not in out


def test_order_by_scores_keeps_top_k():
    assert order_by_scores(["a", "b", "c"], [0.1, 0.9, 0.5], k=2) == ["b", "c"]


def test_retrieval_pack_both_gold():
    examples = [{"id": "1", "gold_titles": ["A", "B"]}]
    got = retrieval_pack(examples, {"1": ["A", "B", "C"]}, k=10)
    assert got["recall"] == 1.0
    assert got["both_gold_rate"] == 1.0
    assert got["slices"]["all"] == 1

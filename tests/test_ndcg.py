from posttrain.eval.metrics import title_ndcg


def test_ndcg_perfect_at_2():
    gold = ["Ada", "Note G"]
    got = ["Ada", "Note G", "Decoy"]
    assert title_ndcg(got, gold, k=2) == 1.0


def test_ndcg_second_slot_is_worse():
    gold = ["Ada"]
    late = title_ndcg(["Decoy", "Ada"], gold, k=2)
    early = title_ndcg(["Ada", "Decoy"], gold, k=2)
    assert late < early

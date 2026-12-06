from posttrain.retrieve.embedder_train import mnrl_texts, split_by_query


def test_mnrl_texts_keep_hard_neg():
    rows = [
        {"query": "q", "gold_text": "gold", "neg_text": "hard"},
        {"query": "q", "gold_text": "gold", "neg_text": "hard"},
    ]
    texts = mnrl_texts(rows, use_hard_neg=True)
    assert texts == [["q", "gold", "hard"]]


def test_mnrl_texts_can_drop_hard_neg():
    rows = [{"query": "q", "gold_text": "gold", "neg_text": "hard"}]
    texts = mnrl_texts(rows, use_hard_neg=False)
    assert texts == [["q", "gold"]]


def test_split_by_query_holds_out_whole_queries():
    rows = [
        {"query": "qa", "gold_text": "g1", "neg_text": "n1"},
        {"query": "qa", "gold_text": "g2", "neg_text": "n2"},
        {"query": "qb", "gold_text": "g3", "neg_text": "n3"},
        {"query": "qc", "gold_text": "g4", "neg_text": "n4"},
    ]
    train, dev = split_by_query(rows, dev_frac=0.5, seed=0)
    train_q = {r["query"] for r in train}
    dev_q = {r["query"] for r in dev}
    assert train_q.isdisjoint(dev_q)
    assert train_q | dev_q == {"qa", "qb", "qc"}
    assert not (train_q & dev_q)

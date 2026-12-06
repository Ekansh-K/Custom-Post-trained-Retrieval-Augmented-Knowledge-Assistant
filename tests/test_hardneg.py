from posttrain.retrieve.hardneg import mine_triples


def test_hardneg_skips_gold_and_keeps_decoy():
    examples = [{"question": "Who?", "gold_titles": ["Ada"]}]

    def search_fn(q, k):
        return [("Ada", 0.9), ("Decoy", 0.8), ("Other", 0.1)][:k]

    def get_text(doc_id):
        return {"Ada": "notes", "Decoy": "noise", "Other": "x"}[doc_id]

    rows = mine_triples(examples, search_fn, get_text, k=3, n_neg=1)
    assert len(rows) == 1
    assert rows[0]["gold_id"] == "Ada"
    assert rows[0]["neg_id"] == "Decoy"
    assert rows[0]["neg_id"] not in examples[0]["gold_titles"]

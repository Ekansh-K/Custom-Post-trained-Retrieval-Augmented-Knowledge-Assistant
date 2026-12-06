from posttrain.eval.oracle import inject_missing_gold, oracle_slice


def _ex():
    return {
        "id": "1",
        "gold_titles": ["Ada Lovelace", "Note G"],
        "paragraphs": [
            {"title": "Ada Lovelace", "text": "Ada wrote notes."},
            {"title": "Note G", "text": "Note G is famous."},
            {"title": "Decoy", "text": "noise"},
        ],
    }


def test_inject_prepends_missing_gold_and_keeps_retrieved():
    pack = inject_missing_gold(_ex(), ["Decoy", "Ada Lovelace"], k=2)
    titles = [p["title"] for p in pack]
    assert titles[0] == "Note G"
    assert "Ada Lovelace" in titles
    assert "Decoy" in titles
    assert pack[0]["text"] == "Note G is famous."


def test_oracle_slice_counts_injected():
    info = oracle_slice(_ex(), ["Decoy", "Ada Lovelace"], k=2)
    assert info["slice"] == "partial"
    assert info["n_injected"] == 1
    full = oracle_slice(_ex(), ["Ada Lovelace", "Note G"], k=2)
    assert full["n_injected"] == 0
    assert full["slice"] == "all"
from posttrain.eval.preds import dump_preds, em_list, load_preds


def test_dump_and_load_preds(tmp_path):
    path = tmp_path / "preds.jsonl"
    examples = [{"id": "1", "answer": "Ada"}, {"id": "2", "answer": "Bob"}]
    dump_preds(path, examples, {"1": "the Ada", "2": "nope"})
    rows = load_preds(path)
    assert em_list(rows) == [1, 0]
    assert rows[0]["pred"] == "the Ada"

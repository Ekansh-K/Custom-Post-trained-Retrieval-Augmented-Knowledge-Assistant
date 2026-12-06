from posttrain.data.splits import load_id_set, sample_eval_ids, sample_heldout_ids


def test_sample_eval_ids_reproducible_and_citation_subset():
    examples = [
        {"id": str(i), "type": "bridge" if i % 2 == 0 else "comparison", "level": "hard"}
        for i in range(50)
    ]
    a = sample_eval_ids(examples, n_items=10, n_citation=4, seed=42)
    b = sample_eval_ids(examples, n_items=10, n_citation=4, seed=42)
    assert a == b
    assert len(a["eval_ids"]) == 10
    assert set(a["citation_ids"]).issubset(set(a["eval_ids"]))
    assert len(a["citation_ids"]) == 4


def test_sample_heldout_ids_disjoint_from_exclude():
    examples = [
        {"id": str(i), "type": "bridge" if i % 2 == 0 else "comparison", "level": "hard"}
        for i in range(80)
    ]
    exclude = {str(i) for i in range(10)}
    ids = sample_heldout_ids(examples, n_items=20, exclude=exclude, seed=99)
    assert len(ids) == 20
    assert not set(ids) & exclude
    again = sample_heldout_ids(examples, n_items=20, exclude=exclude, seed=99)
    assert ids == again


def test_load_id_set_reads_list_and_skips_missing(tmp_path):
    p = tmp_path / "ids.json"
    p.write_text('["a", "b"]', encoding="utf-8")
    assert load_id_set(p, tmp_path / "nope.json") == {"a", "b"}

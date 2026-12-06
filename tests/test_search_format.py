from posttrain.rl.search_format import parse_model_turn


def test_parse_search_tag():
    p = parse_model_turn("let me look\n<search>Ada Lovelace notes</search>\n")
    assert p["kind"] == "search"
    assert p["query"] == "Ada Lovelace notes"


def test_parse_short_answer():
    p = parse_model_turn("Ada Lovelace")
    assert p["kind"] == "answer"
    assert p["answer"] == "Ada Lovelace"


def test_parse_malformed_open_tag():
    p = parse_model_turn("<search>no close")
    assert p["kind"] == "malformed"

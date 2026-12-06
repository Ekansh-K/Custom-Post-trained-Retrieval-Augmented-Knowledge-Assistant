from posttrain.generate.prompts import format_rag_prompt, format_raft_prompt


def test_prompt_includes_titles_and_question():
    p = format_rag_prompt("Who?", [{"title": "Ada", "text": "Ada wrote notes."}])
    assert "Ada" in p
    assert "Who?" in p
    assert "Answer:" in p
    assert "[1]" in p


def test_raft_prompt_asks_for_quotes_not_bare_answer_suffix():
    p = format_raft_prompt("Who?", [{"title": "Ada", "text": "Ada wrote notes."}])
    assert "[1] Title: Ada" in p
    assert "Who?" in p
    assert "##begin_quote##" in p
    assert "##Answer:" in p
    assert not p.strip().endswith("Answer:")

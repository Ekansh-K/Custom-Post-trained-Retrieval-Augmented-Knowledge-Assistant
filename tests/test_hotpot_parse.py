from posttrain.data.hotpot import parse_example, build_corpus

RAW = {
    "id": "abc",
    "question": "Who wrote X?",
    "answer": "Ada",
    "type": "bridge",
    "level": "medium",
    "supporting_facts": {"title": ["Ada Lovelace", "Note G"], "sent_id": [0, 1]},
    "context": {
        "title": ["Ada Lovelace", "Note G", "Decoy"],
        "sentences": [["Ada wrote notes."], ["Lead-in.", "Note G is famous."], ["Unrelated."]],
    },
}


def test_parse_gold_titles_and_paragraphs():
    ex = parse_example(RAW)
    assert ex["gold_titles"] == ["Ada Lovelace", "Note G"]
    assert len(ex["paragraphs"]) == 3
    assert ex["paragraphs"][0]["text"] == "Ada wrote notes."


def test_parse_keeps_sentences_and_fact_pairs():
    ex = parse_example(RAW)
    assert ex["paragraphs"][0]["sentences"] == ["Ada wrote notes."]
    assert ex["supporting_facts"] == [
        {"title": "Ada Lovelace", "sent_id": 0},
        {"title": "Note G", "sent_id": 1},
    ]


def test_build_corpus_last_wins_on_title_collision():
    examples = [
        {
            "paragraphs": [
                {"title": "Same", "text": "first"},
                {"title": "Other", "text": "keep"},
            ]
        },
        {
            "paragraphs": [
                {"title": "Same", "text": "second"},
            ]
        },
    ]
    corpus = build_corpus(examples)
    by_id = {d["doc_id"]: d for d in corpus}
    assert by_id["Same"]["text"] == "second"
    assert by_id["Same"]["title"] == "Same"
    assert by_id["Other"]["text"] == "keep"
    assert len(corpus) == 2

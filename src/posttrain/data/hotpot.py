def parse_example(raw: dict) -> dict:
    titles = raw["context"]["title"]
    sentences = raw["context"]["sentences"]
    paragraphs = [
        {"title": title, "text": " ".join(sents), "sentences": list(sents)}
        for title, sents in zip(titles, sentences)
    ]
    fact_titles = list(raw["supporting_facts"]["title"])
    fact_ids = list(raw["supporting_facts"]["sent_id"])
    return {
        "id": raw["id"],
        "question": raw["question"],
        "answer": raw["answer"],
        "type": raw["type"],
        "level": raw["level"],
        "gold_titles": fact_titles,
        "supporting_facts": [
            {"title": t, "sent_id": int(i)} for t, i in zip(fact_titles, fact_ids)
        ],
        "paragraphs": paragraphs,
    }


def build_corpus(examples: list[dict]) -> list[dict]:
    by_title: dict[str, dict] = {}
    for ex in examples:
        for para in ex["paragraphs"]:
            title = para["title"]
            by_title[title] = {
                "doc_id": title,
                "title": title,
                "text": para["text"],
            }
    return list(by_title.values())

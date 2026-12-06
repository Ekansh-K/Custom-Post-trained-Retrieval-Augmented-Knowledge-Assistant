from posttrain.data.docstore import JsonlDocStore
from posttrain.eval.qa import eval_qa
from posttrain.eval.retrieval import eval_retrieval
from posttrain.generate.prompts import format_rag_prompt


def test_jsonl_docstore(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        '{"doc_id": "Ada", "title": "Ada", "text": "notes"}\n'
        '{"doc_id": "Note G", "title": "Note G", "text": "engine"}\n',
        encoding="utf-8",
    )
    store = JsonlDocStore.build(path)
    row = store.get("Note G")
    assert row["text"] == "engine"
    store.close()


def test_eval_retrieval_and_qa():
    examples = [
        {"id": "1", "question": "q", "answer": "Ada", "gold_titles": ["Ada", "Note G"]},
    ]

    def search_fn(question, k):
        return [("Ada", 1.0), ("Decoy", 0.5), ("Note G", 0.1)][:k]

    metrics = eval_retrieval(examples, search_fn, ks=(2, 3))
    assert metrics["recall@2"] == 0.5
    assert metrics["recall@3"] == 1.0
    qa = eval_qa(examples, {"1": "the ada"})
    assert qa["em"] == 1.0

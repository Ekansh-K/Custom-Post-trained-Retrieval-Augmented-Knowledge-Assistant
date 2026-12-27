"""Candidate selection must rely only on the question, answer and retrieved passages."""
from collections import Counter
from copy import deepcopy

import pytest

from posttrain.eval.answer_review import propose
from scripts.check_answer_review import audit, credit_checks, eligible, summarize_credits
from scripts.eval_answer_review import compare


def test_linked_credit_requires_an_unambiguous_work_and_subject():
    question = "Mira Kent wrote the film directed by whom?"
    docs = [{"title": "Mira Kent", "text": 'Mira Kent wrote "Winter Road" and "Summer Sun".'},
            {"title": "Unrelated", "text": "A film directed by Lou Moss."},
            {"title": "Winter Road (film)", "text": "Directed by Ali Chen and starring Jane Cooper."}]
    assert propose(question, "Lou Moss", docs) == {
        "kind": "linked_credit", "answer": "Ali Chen", "sources": ["Mira Kent", "Winter Road (film)"]}
    assert propose(question, "Ali Chen", docs) is None
    assert propose(question, "Lou Moss", docs[1:]) is None
    assert propose("Mira Kent appeared in what year?", "2007", docs) is None
    docs.append({"title": "Summer Sun", "text": "Directed by Rui Lee."})
    assert propose(question, "Lou Moss", docs) is None


def test_biography_requires_a_matching_initial_or_explicit_alias():
    docs = [{"title": "Mira D. Kent", "text": "Mira Dora Kent (born 1975) is an artist."}]
    assert propose("Which artist?", "Mira D. Kent", docs)["answer"] == "Mira Dora Kent"
    assert propose("Mira D. Kent or Sam White?", "Mira D. Kent", docs) is None
    assert propose("Which artist?", "Mira D. Kent", docs * 2) is None
    docs[0]["text"] = "Mira Jane Kent (born 1975) is an artist."
    assert propose("Which artist?", "Mira D. Kent", docs) is None
    alias = [{"title": "Dawn", "text": "Mira Kent (born 1975), known professionally as Dawn, is an artist."}]
    assert propose("Which artist?", "Dawn", alias)["answer"] == "Mira Kent"
    assert propose("What stage name does she use?", "Dawn", alias) is None
    assert propose("Which artist?", "", alias) is None


def test_review_counts_losses_without_changing_the_saved_answer():
    response = {"question": "Which artist?", "answer": "Mira D. Kent", "passages": [
        {"title": "Mira D. Kent", "text": "Mira Dora Kent (born 1975) is an artist."}]}
    gold = {"id": "1", "question": response["question"], "answer": response["answer"],
            "supporting_facts": [], "paragraphs": []}
    row = {"id": "1", "response": response, "em": 1, "gold": gold["answer"]}
    saved = deepcopy(row)
    result = compare([gold], [row])
    assert result["paired"]["a_only"] == 1 and result["exact_after"] == 0
    assert row == saved
    with pytest.raises(ValueError, match="Saved answer"):
        compare([gold], [{**row, "em": 0}])


def test_stress_check_filters_excluded_batches_and_duplicate_questions(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "examples.parquet"
    rows = [{"id": "reserved", "question": "Hidden?"}] * 256 + [
        {"id": "old", "question": "Known question?"},
        {"id": "new", "question": "Who wrote this?"},
        {"id": "copy", "question": "WHO wrote this"}]
    pq.write_table(pa.Table.from_pylist([dict(r, context="unused", answer="unused", supporting_facts="unused")
                                         for r in rows]), path)
    counts = Counter()
    selected = list(eligible([path], {"reserved"}, {"known question"}, counts))
    assert [r["id"] for r in selected] == ["new"]
    assert counts == {"source_rows": 259, "excluded_ids": 256, "duplicate_questions": 2}


def test_stress_check_detects_a_credit_from_the_wrong_work(monkeypatch):
    def wrong_credit(question, answer, passages):
        return {"kind": "linked_credit", "answer": "Lou Moss", "sources": ["Mira Kent", "Winter Road"]}

    monkeypatch.setattr("scripts.check_answer_review.propose", wrong_credit)
    row = {"id": "q", "question": 'Mira Kent starred in "Winter Road 2", directed by whom?',
           "context": {"title": ["Mira Kent", "Winter Road", "Winter Road 2"],
                       "sentences": [['Mira Kent starred in "Winter Road".'],
                                     ["Directed by Lou Moss."], ["Directed by Ali Chen."]]},
           "answer": "Ali Chen", "supporting_facts": {"title": ["Mira Kent", "Winter Road 2"]}}
    cases = []
    result = audit([row], credit_cases=cases)
    assert result["totals"]["credit_losses_outside_support_with_all_titles_present"] == 1
    assert result["totals"]["credit_proposals"] == 1
    assert result["regressions"][0]["work_outside_support"]
    assert cases == [{"id": "q", "work": "Winter Road", "credit": "Lou Moss", "quoted_title": False,
                      "single_credit": True, "exact": False}]


def test_credit_title_requires_one_explicit_unambiguous_work():
    docs = [{"title": "Winter Road (film)", "text": "Directed by Lou Moss."}]
    candidate = {"answer": "Lou Moss", "sources": ["Mira Kent", docs[0]["title"]]}
    question = 'Mira Kent starred in “WINTER  ROAD”, directed by whom?'
    assert credit_checks(question, docs, candidate)["quoted_title"]
    for title in ('Winter Road', '"Winter Road 2"', '"Winter Road" and "Summer Sun"'):
        assert not credit_checks(f"{title} directed by whom?", docs, candidate)["quoted_title"]
    docs.append({"title": "Winter Road (1995 film)", "text": "Directed by Ali Chen."})
    assert not credit_checks(question, docs, candidate)["quoted_title"]


@pytest.mark.parametrize("text, accepted", [
    ("Created by Lou Moss. Another sentence.", True),
    ("Created by Lou Moss and featuring Ali Chen.", True),
    ("Created by Lou Moss, Ali Chen, and Mira Kent.", False),
    ("Created by Lou Moss and Ali Chen.", False),
    ("Co-created by Lou Moss.", False),
    ("Created by Lou Moss. The sequel was created by Ali Chen.", False),
    ("Directed by Lou Moss.", False),
])
def test_credit_ending_checks_the_requested_role(text, accepted):
    docs = [{"title": "Winter Road", "text": text}]
    candidate = {"answer": "Lou Moss", "sources": ["Mira Kent", "Winter Road"]}
    checks = credit_checks('Who starred in "Winter Road", created by whom?', docs, candidate)
    assert checks == {"quoted_title": True, "single_credit": accepted}


def test_credit_summary_counts_matching_suggestions_lost_to_each_check():
    cases = [{"quoted_title": title, "single_credit": single, "exact": exact}
             for title, single, exact in [(True, True, True), (True, False, False), (False, True, True)]]
    summary = summarize_credits(cases)
    assert summary["baseline"]["exact_kept"] == 2
    assert summary["quoted_title"]["inexact_kept"] == 1
    assert summary["single_credit"]["exact_blocked"] == 0
    assert summary["both"] == {"exact_kept": 1, "inexact_kept": 0, "exact_blocked": 1, "inexact_blocked": 1}


def test_stress_check_separates_title_probes_from_reference_preservation():
    row = {"id": "q", "question": "Which artist?", "context": {"title": ["Mira D. Kent"],
           "sentences": [["Mira Dora Kent (born 1975) is an artist."]]}, "answer": "Mira Dora Kent"}
    result = audit([row])
    assert result["totals"]["expansion_only_exact"] == 1
    assert not result["regressions"]

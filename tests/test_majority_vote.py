from posttrain.eval.metrics import exact_match, normalize_answer
from posttrain.eval.pass_at_k import majority_vote


def test_majority_vote_picks_normalized_mode():
    samples = ["the Ada", "Ada", "wrong", "ADA"]
    voted = majority_vote(samples)
    assert normalize_answer(voted) == "ada"
    assert exact_match(voted, "Ada") == 1


def test_majority_vote_tie_keeps_first_mode():
    samples = ["Ada", "Bob", "Ada", "Bob"]
    assert majority_vote(samples) == "Ada"


def test_majority_vote_empty():
    assert majority_vote([]) == ""


def test_grounded_pick_prefers_span_in_passage():
    from posttrain.eval.pass_at_k import grounded_pick

    samples = ["Mars", "Ada Lovelace"]
    passages = [{"title": "Ada Lovelace", "text": "Ada Lovelace wrote notes."}]
    assert grounded_pick(samples, passages) == "Ada Lovelace"

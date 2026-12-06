from posttrain.rl.search_loop import run_search_episode, search_user_prompt


def test_search_user_prompt_mentions_tag():
    p = search_user_prompt("Who?", [{"title": "Ada", "text": "notes"}])
    assert "<search>" in p
    assert "Who?" in p


def test_episode_answers_without_search():
    def gen(_p):
        return "Ada"

    def retrieve(_q):
        raise AssertionError("no retrieve")

    out = run_search_episode(gen, retrieve, "Who?", [{"title": "Ada", "text": "notes"}])
    assert out["final_answer"] == "Ada"
    assert out["hops"] == 0
    assert out["malformed"] is False
    assert "Who?" in out["last_prompt"]


def test_episode_one_extra_search_then_answer():
    calls = {"n": 0}

    def gen(_p):
        calls["n"] += 1
        if calls["n"] == 1:
            return "<search>Note G</search>"
        return "Ada"

    seen = []

    def retrieve(q):
        seen.append(q)
        return [{"title": "Note G", "text": "famous"}]

    out = run_search_episode(gen, retrieve, "Who?", [{"title": "Ada", "text": "notes"}])
    assert seen == ["Note G"]
    assert out["hops"] == 1
    assert out["final_answer"] == "Ada"

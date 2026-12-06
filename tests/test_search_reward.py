from posttrain.rl.search_reward import search_reward


def test_em_no_penalty():
    assert search_reward("the Ada", "Ada", malformed=False) == 1.0


def test_malformed_has_distinct_penalty():
    assert search_reward("Ada", "Ada", malformed=True) == 0.8
    assert search_reward("wrong", "Ada", malformed=True) == -0.2

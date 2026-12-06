from posttrain.rl.reward import completion_text, em_reward, group_has_variance


def test_completion_text_unwraps_chat():
    assert completion_text("Ada") == "Ada"
    assert completion_text([{"role": "assistant", "content": "Ada Lovelace"}]) == "Ada Lovelace"


def test_em_reward_normalizes_like_hotpot():
    rewards = em_reward(
        completions=["the Ada", "wrong", [{"role": "assistant", "content": "Ada"}]],
        answer=["Ada", "Ada", "Ada"],
    )
    assert rewards == [1.0, 0.0, 1.0]


def test_group_has_variance():
    assert group_has_variance([1.0, 0.0, 1.0]) is True
    assert group_has_variance([0.0, 0.0, 0.0]) is False
    assert group_has_variance([1.0, 1.0]) is False

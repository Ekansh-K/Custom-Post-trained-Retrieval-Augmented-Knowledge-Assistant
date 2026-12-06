import pytest

from posttrain.rl.trajectory import Trajectory, group_advantages, rollout


class CharacterTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return messages[0]["content"] + "\nAssistant:"

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i)


def test_rollout_preserves_query_answer_and_masks_observation():
    tok = CharacterTokenizer()
    completions = ["<search>\nAda notes\n</search>", "<answer>Ada</answer>"]
    histories = []

    def turn(model, tokenizer, history, max_new_tokens, **kwargs):
        histories.append(list(history))
        text = completions[len(histories) - 1]
        # Keep a stopping token that disappears on decode, to catch retokenization.
        return tok.encode(text) + [0], text, "tag"

    ep = rollout(None, tok, "Who?", [], lambda q: [{"title": q, "text": "observed fact"}],
                 turn_fn=turn, max_context=2000)
    assert ep.final_answer == "Ada"
    assert ep.queries == ["Ada notes"]
    assert ep.input_ids[:len(histories[1])] == histories[1]
    for t in ep.turns:
        assert ep.action_mask[t["start"]:t["end"]] == [1] * (t["end"] - t["start"])
        assert ep.input_ids[t["end"] - 1] == 0
    obs = slice(ep.turns[0]["end"], ep.turns[1]["start"])
    assert obs.stop > obs.start
    assert not any(ep.action_mask[obs])
    assert "observed fact" in "".join(chr(i) for i in ep.input_ids[obs])


def test_limits_do_not_reward_partial_answers_or_discard_history():
    tok = CharacterTokenizer()
    ep = rollout(None, tok, "Who?", [], lambda q: [], max_context=1000,
                 turn_fn=lambda *a, **k: ([2, 3], "Ada", "length"))
    assert ep.final_answer == ""
    assert ep.stop_reason == "completion_limit"
    assert ep.input_ids[-2:] == [2, 3]
    with pytest.raises(ValueError, match="Initial prompt"):
        rollout(None, tok, "Who?", [], None, max_context=2)


def test_group_advantages_have_outcome_signal_only_when_rewards_differ():
    assert group_advantages([0, 0, 0]) == [0, 0, 0]
    assert group_advantages([1, 1]) == [0, 0]
    assert group_advantages([-0.2, 0])[0] < 0
    assert group_advantages([0, 1])[1] > 0
    with pytest.raises(ValueError):
        group_advantages([float("nan")])


def test_observation_truncation_preserves_delimiters():
    from posttrain.rl.trajectory import observation_ids
    tok = CharacterTokenizer()
    ids = observation_ids(tok, [{"title": "Ada", "text": "x" * 1000}], 64)
    text = ''.join(chr(i) for i in ids)
    assert len(ids) == 64
    assert text.startswith('<information>\n')
    assert text.endswith('\n</information>\n')


def test_actual_loss_credits_early_query_and_final_answer_only():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from posttrain.rl.trajectory import action_logprobs, clipped_loss

    class PositionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.zeros(1, 7, 8))

        def forward(self, **kwargs):
            return SimpleNamespace(logits=self.scores)

    model = PositionModel()
    # prompt=1, query=2,3, retrieved observation=4,5, answer=6, EOS=7.
    ep = Trajectory([1, 2, 3, 4, 5, 6, 7], [0, 1, 1, 0, 0, 1, 1])
    old = action_logprobs(model, ep).detach()
    current = action_logprobs(model, ep)
    loss, _ = clipped_loss(current, old, old, 1.0, clip=0.2, beta=0.02)
    loss.backward()
    grads = model.scores.grad.abs().sum(-1)[0]
    assert grads[0] > 0 and grads[1] > 0  # Query tokens receive reward credit.
    assert grads[2] == 0 and grads[3] == 0  # Retrieved tokens are not targets.
    assert grads[4] > 0 and grads[5] > 0  # Answer and EOS receive reward credit.
    assert grads[6] == 0


def test_clipping_and_reference_kl_use_aligned_tokens():
    torch = pytest.importorskip("torch")
    from posttrain.rl.trajectory import clipped_loss

    current = torch.tensor([0.0, 0.0], requires_grad=True)
    old = torch.tensor([-2.0, -2.0])
    loss, kl = clipped_loss(current, old, current.detach(), 1.0, clip=0.2, beta=0)
    assert float(loss.detach()) == pytest.approx(-1.2)
    loss.backward()
    assert torch.equal(current.grad, torch.zeros(2))
    assert float(kl) == 0


def test_supervised_tool_trace_requires_visible_supporting_facts():
    from posttrain.rl.trajectory import supervised_search_trace
    tok = CharacterTokenizer()
    row = {'question': 'Who wrote notes?', 'answer': 'Ada', 'gold_titles': ['Ada'],
           'supporting_facts': [{'title': 'Ada', 'sent_id': 0}],
           'paragraphs': [{'title': 'Ada', 'sentences': ['Ada wrote notes.']}]}
    cfg = {'max_searches': 2, 'max_observation_tokens': 128, 'max_context': 2000}
    retrieve = lambda query: [{'title': 'Ada', 'text': 'Ada wrote notes.'}]
    trace = supervised_search_trace(tok, row, [], retrieve, cfg)
    assert trace.queries == ['Ada']
    assert trace.final_answer == 'Ada'
    assert trace.stop_reason == 'supervised'
    assert supervised_search_trace(tok, row, [], lambda q: [{'title':'Ada','text':'unrelated'}], cfg) is None
    row['question'] = 'Ada wrote notes. Who did that?'
    assert supervised_search_trace(tok, row, [], lambda q: [{'title':'Ada','text':'unrelated'}], cfg) is None

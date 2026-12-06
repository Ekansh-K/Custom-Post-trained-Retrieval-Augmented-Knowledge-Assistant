from copy import deepcopy

import pytest

from posttrain.rl.corrections import correction_trace
from posttrain.rl.trajectory import Trajectory, rollout
from test_tool_diagnosis import CharacterTokenizer


def case(*, complete=False, searched=True):
    tok = CharacterTokenizer()
    alpha = {'title': 'Alpha', 'text': 'Alpha introduces Beta.'}
    beta = {'title': 'Beta', 'text': 'Beta is from Rome.'}
    row = {'id': 'train', 'question': 'Where is Beta, introduced by Alpha, from?', 'answer': 'Rome',
           'paragraphs': [{'title': 'Alpha', 'sentences': [alpha['text']]},
                          {'title': 'Beta', 'sentences': [beta['text']]}],
           'supporting_facts': [{'title': 'Alpha', 'sent_id': 0}, {'title': 'Beta', 'sent_id': 0}]}
    initial = [alpha, beta] if complete else [alpha]
    cfg = {'max_context': 4000, 'max_new_tokens': 100, 'max_observation_tokens': 100, 'max_searches': 2}
    retrieve = lambda q: [beta if q == 'Beta' else alpha]
    calls = []
    def turn(model, tokenizer, history, max_new_tokens, **kwargs):
        text = '<search>Alpha</search>' if searched and not calls else '<answer>Paris</answer>'
        calls.append(text)
        return tok.encode(text), text, 'tag'
    ep = rollout(None, tok, row['question'], initial, retrieve, turn_fn=turn,
                 max_context=4000, max_new_tokens=100, max_observation_tokens=100, sample=False).to_dict()
    data = {'train': [row], 'dev': [{'id': 'dev'}], 'reserved_audit_ids': ['audit'],
            'excluded_ids': ['final'], 'corpus': [alpha, beta],
            'diagnostic_parent': {'evidence_packs': {'train': initial}}}
    return tok, data, ep, retrieve, cfg


def test_repair_teaches_second_search_without_rewarding_the_old_search():
    tok, data, ep, retrieve, cfg = case()
    result, reason = correction_trace(tok, data, 'train', ep, retrieve, cfg)
    assert reason == 'search_continuation'
    trace = Trajectory(**result['trajectory'])
    cut = ep['turns'][-1]['start']
    assert trace.input_ids[:cut] == ep['input_ids'][:cut]
    assert not any(trace.action_mask[:cut])
    assert trace.queries == ['Beta'] and result['previous_queries'] == ['Alpha']
    first, answer = trace.turns
    assert first['start'] == cut
    assert not any(trace.action_mask[first['end']:answer['start']])
    assert all(trace.action_mask[answer['start']:])
    assert trace.final_answer == 'Rome'
    assert 'Paris' not in tok.decode(trace.input_ids)
    from posttrain.rl.corrections import audit_correction
    audit_correction(tok, data, result, ep, retrieve, cfg)
    bad = deepcopy(result)
    bad['trajectory']['action_mask'][0] = 1
    with pytest.raises(ValueError, match='prefix or mask'):
        audit_correction(tok, data, bad, ep, retrieve, cfg)


def test_answer_repair_keeps_complete_context_and_changes_only_the_target():
    tok, data, ep, retrieve, cfg = case(complete=True, searched=False)
    result, reason = correction_trace(tok, data, 'train', ep, retrieve, cfg)
    assert reason == 'answer_repair'
    trace = Trajectory(**result['trajectory'])
    assert not trace.queries and len(trace.turns) == 1
    assert tok.decode([i for i, m in zip(trace.input_ids, trace.action_mask) if m]) == '<answer>Rome</answer>'


@pytest.mark.parametrize('id', ['dev', 'audit', 'final', 'missing'])
def test_labels_outside_training_are_never_accepted(id):
    tok, data, ep, retrieve, cfg = case()
    with pytest.raises(ValueError, match='training IDs only'):
        correction_trace(tok, data, id, ep, retrieve, cfg)


def test_repair_does_not_exceed_remaining_search_or_context_budget():
    tok, data, ep, retrieve, cfg = case()
    assert correction_trace(tok, data, 'train', ep, retrieve, {**cfg, 'max_searches': 1}) == (None, 'incomplete_support')
    assert correction_trace(tok, data, 'train', ep, retrieve, {**cfg, 'max_context': len(ep['input_ids'])}) == (None, 'context_budget')


def test_source_observations_and_masks_are_replayed_before_correction():
    tok, data, ep, retrieve, cfg = case()
    bad = deepcopy(ep)
    bad['input_ids'][ep['turns'][0]['end'] + 15] += 1
    with pytest.raises(ValueError, match='observation differs'):
        correction_trace(tok, data, 'train', bad, retrieve, cfg)
    bad = deepcopy(ep)
    bad['action_mask'][ep['turns'][0]['end']] = 1
    with pytest.raises(ValueError, match='observation differs'):
        correction_trace(tok, data, 'train', bad, retrieve, cfg)


def test_unrecoverable_evidence_does_not_become_a_labeled_success():
    tok, data, ep, retrieve, cfg = case()
    result = correction_trace(tok, data, 'train', ep, lambda q: retrieve('Alpha'), cfg)
    assert result == (None, 'no_visible_query_with_fact_gain')


def test_correct_source_answer_is_not_selected_as_an_error():
    tok, data, ep, retrieve, cfg = case(complete=True, searched=False)
    start = ep['turns'][-1]['start']
    ep['input_ids'] = ep['input_ids'][:start] + tok.encode('<answer>Rome</answer>')
    ep['action_mask'] = [0] * start + [1] * (len(ep['input_ids']) - start)
    ep['turns'][-1]['end'] = len(ep['input_ids'])
    ep['final_answer'] = 'Rome'
    assert correction_trace(tok, data, 'train', ep, retrieve, cfg) == (None, 'already_correct')


def test_repair_runs_actual_causal_loss_and_backward():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    from posttrain.rl.trajectory import action_logprobs
    torch.set_num_threads(1)
    tok, data, ep, retrieve, cfg = case()
    result, _ = correction_trace(tok, data, 'train', ep, retrieve, cfg)
    trace = Trajectory(**result['trajectory'])
    model = GPT2LMHeadModel(GPT2Config(vocab_size=128, n_positions=2048, n_embd=8, n_layer=1, n_head=1))
    lp = action_logprobs(model, trace)
    assert len(lp) == sum(trace.action_mask)
    loss = -lp.mean()
    loss.backward()
    assert torch.isfinite(loss) and model.lm_head.weight.grad.norm() > 0


def test_census_rejects_missing_training_ids_and_excludes_identical_targets():
    from posttrain.rl.corrections import correction_study
    tok, data, ep, retrieve, cfg = case(complete=True, searched=False)
    result, _ = correction_trace(tok, data, 'train', ep, retrieve, cfg)
    data['grounded_ablation'] = {'pairs': [{'id': 'train', 'grounded': result['trajectory']}]}
    study = correction_study(tok, data, [{'id': 'train', 'trajectory': ep}], retrieve, cfg)
    assert not study['summary']['ready'] and not study['pairs']
    assert study['summary']['eligible_identical_to_ordinary'] == 1
    with pytest.raises(ValueError, match='every training ID'):
        correction_study(tok, data, [], retrieve, cfg)

from copy import deepcopy

import pytest

from posttrain.rl.access import AccessEnvironment, fingerprint
from posttrain.rl.census import (
    annotation_quality, fact_ids, reachable_queries, reward_group_diagnosis, sample_plan, validate_training,
)
from test_tool_diagnosis import CharacterTokenizer


def test_training_census_rejects_development_and_reserved_data():
    rows = [{'id': 'train', 'question': 'Who is the director?'}]
    data = {'train': rows, 'dev': [], 'data_hash': fingerprint(rows), 'excluded_ids': ['heldout'],
            'reserved_audit_ids': ['reserved'], 'excluded_question_hashes': []}
    cfg = {'train_rows': 1, 'sample_questions': 1, 'num_generations': 4, 'seed': 42}
    validate_training(data, cfg)
    changed = deepcopy(data); changed['dev'] = [{'id': 'dev'}]
    with pytest.raises(ValueError, match='no development'): validate_training(changed, cfg)
    changed = deepcopy(data); changed['reserved_audit_ids'] = ['train']
    with pytest.raises(ValueError, match='reserved'): validate_training(changed, cfg)
    first = sample_plan(rows, cfg)
    assert len(set(first[0]['seeds'])) == 4
    assert first == sample_plan([{**rows[0], 'answer': 'changed', 'supporting_facts': ['invalid']}], cfg)


def test_annotation_flags_are_proxies_not_automatic_relabeling():
    row = {'answer': '1968', 'paragraphs': [{'title': 'Namesake', 'sentences': ['Named for Don, not Luis, who won in 1968.']}],
           'supporting_facts': [{'title': 'Namesake', 'sent_id': 0}]}
    from posttrain.eval.metrics import normalize_answer
    full = {'Namesake': normalize_answer(row['paragraphs'][0]['sentences'][0])}
    quality = annotation_quality(row, full, {'Namesake': 'Named for Don'})
    assert quality['valid_indices']
    assert 'negation_or_contrast_in_support_review_proxy' in quality['flags']
    assert 'support_unavailable_in_all_retained_prefixes' in quality['flags']
    assert fact_ids(row, row['paragraphs'][0]['sentences'][0]) == {0}
    invalid = deepcopy(row); invalid['supporting_facts'][0]['sent_id'] = 5
    assert not annotation_quality(invalid, full, full)['valid_indices']
    assert fact_ids(invalid, 'anything') is None


def test_f1_can_distinguish_an_all_wrong_em_group_without_training():
    group = [{'id': 'q', 'em': 0, 'f1': value, 'trajectory': {'stop_reason': 'answer'}} for value in [0., .5, 0., .25]]
    diagnoses = [{'initial_fact_ids': [], 'final_fact_ids': facts, 'fact_gaps': [{}, {}]} for facts in [[], [0], [], [0, 1]]]
    result = reward_group_diagnosis(group, diagnoses)
    assert result['all_em_zero'] and not result['em_variable']
    assert result['em_advantages'] == [0.] * 4
    assert result['f1_variable'] and result['floor_variable'] and result['evidence_progress_variable']
    assert result['f1_answer_floor'] == [.1, .5, .1, .25]
    assert result['f1_advantages'][1] > 0


def test_query_probe_candidates_use_public_text_before_answer_scoring():
    corpus = [{'doc_id': title, 'title': title, 'text': text} for title, text in
              [('Bridge', 'The director is Ada.'), ('Other', 'unrelated')]]
    cfg = {'k': 1, 'window_stride': 8, 'seed': 42, 'candidate_query_cap': 32, 'max_observation_tokens': 256,
           'max_new_tokens': 128, 'max_context': 2000, 'max_searches': 2}
    tok = CharacterTokenizer()
    env = AccessEnvironment(corpus, corpus, tok, cfg)
    row = {'id': 'q', 'question': 'Who directed Bridge?', 'answer': 'Ada',
           'paragraphs': [{'title': 'Bridge', 'sentences': ['The director is Ada.']}],
           'supporting_facts': [{'title': 'Bridge', 'sent_id': 0}]}
    episode = {'observations': [], 'trajectory': {'queries': [], 'turns': [{'start': 100}]}}
    initial = [{'title': 'Other', 'text': 'unrelated'}]
    first = reachable_queries(row, episode, initial, env, tok, cfg)
    changed = reachable_queries({**row, 'answer': 'Bridge'}, episode, initial, env, tok, cfg)
    assert [p['query'] for p in first['probes']] == [p['query'] for p in changed['probes']]
    assert {p['query'] for p in first['probes']} == {'Bridge', 'Other'}
    before = next(p for p in first['probes'] if p['query'] == 'Bridge')
    after = next(p for p in changed['probes'] if p['query'] == 'Bridge')
    assert before['gained_fact_ids'] == [0] and before['actionable_under_remaining_budgets']
    assert not before['query_equals_gold'] and after['query_equals_gold']

from copy import deepcopy

import pytest

from posttrain.rl.access import AccessEnvironment, fingerprint, select_fresh
from posttrain.eval.metrics import normalize_answer
from test_tool_diagnosis import CharacterTokenizer


def environment():
    corpus = [{'doc_id': 'A', 'title': 'A', 'text': 'filler ' * 40 + 'RareBridge director Ada. ' + 'end ' * 20},
              {'doc_id': 'B', 'title': 'B', 'text': 'nothing important'}]
    prefixes = [{'title': p['title'], 'text': p['text'][:64]} for p in corpus]
    return AccessEnvironment(corpus, prefixes, CharacterTokenizer(), {'k': 1, 'window_stride': 16})


def test_full_body_access_keeps_documents_and_per_document_budget():
    env = environment()
    baseline = env.pack('RareBridge director?', 'RareBridge', 'prefix')
    treatment = env.pack('RareBridge director?', 'RareBridge', 'search_full')
    assert baseline[0]['title'] == treatment[0]['title'] == 'A'
    assert 'RareBridge' not in baseline[0]['text'] and 'RareBridge' in treatment[0]['text']
    assert len(treatment[0]['text']) <= len(baseline[0]['text'])
    assert env.pack('RareBridge director?', 'RareBridge', 'search_full', initial=True) == baseline
    assert env.pack('RareBridge director?', 'RareBridge', 'all_full', initial=True) == treatment
    env.verify_cache()
    env.cache['RareBridge'] = ['B']
    with pytest.raises(ValueError, match='tie order'):
        env.verify_cache()


def test_no_overlap_preserves_exact_legacy_text_and_labels_are_not_inputs():
    env = environment()
    assert env.pack('the and', 'the and', 'all_full') == env.pack('the and', 'the and', 'prefix')
    public = env.pack('RareBridge director?', 'RareBridge', 'all_full')
    assert public == environment().pack('RareBridge director?', 'RareBridge', 'all_full')


def test_split_selection_excludes_ids_and_normalized_duplicate_questions():
    rows = [{'id': str(i), 'question': q, 'answer': 'uninspected', 'supporting_facts': []}
            for i, q in enumerate(['Old?', 'The new question', 'new question', 'Different?'])]
    selected = select_fresh(rows, ['0'], [], 2)
    assert [r['id'] for r in selected] == ['1', '3']
    changed = deepcopy(rows)
    for row in changed:
        row['answer'] = 'changed'; row['supporting_facts'] = ['invalid']
    assert [r['id'] for r in select_fresh(changed, ['0'], [], 2)] == ['1', '3']
    blocked = [fingerprint(normalize_answer('new question'))]
    assert [r['id'] for r in select_fresh(rows, ['0'], blocked, 1)] == ['3']
    with pytest.raises(ValueError, match='Insufficient'):
        select_fresh(rows, ['0'], blocked, 2)

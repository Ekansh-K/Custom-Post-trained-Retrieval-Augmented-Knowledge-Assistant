from posttrain.rl.coverage import fact_gaps
from posttrain.rl.trajectory import observation_ids
from test_tool_diagnosis import CharacterTokenizer


def classify(text, *, corpus_text=None, initial=(), retrieved=(), budget=200, passage_tokens=100):
    tok = CharacterTokenizer()
    doc = {'title': 'Target', 'text': text if corpus_text is None else corpus_text}
    row = {'paragraphs': [{'title': 'Target', 'sentences': [text]}],
           'supporting_facts': [{'title': 'Target', 'sent_id': 0}]}
    obs = [{'real_titles': [p['title'] for p in retrieved],
            'used_ids': observation_ids(tok, retrieved, budget)}] if retrieved else []
    return fact_gaps(tok, row, list(initial), obs, {'Target': doc}, passage_tokens)[0]['cause']


def test_missing_document_and_corpus_mismatch_have_different_causes():
    assert classify('Supporting sentence.') == 'support_doc_not_retrieved'
    assert classify('Supporting sentence.', corpus_text='Different paragraph.') == 'corpus_mismatch'


def test_individual_prefix_and_aggregate_observation_crops_are_distinguished():
    full = 'Long introduction. ' * 8 + 'Supporting sentence.'
    # Full document was retrieved, but its individual excerpt excludes support.
    assert classify('Supporting sentence.', corpus_text=full,
        retrieved=[{'title': 'Target', 'text': full[:30]}], passage_tokens=30) == 'passage_prefix_crop'
    # Support survives the individual excerpt but not the aggregate observation.
    assert classify('Supporting sentence.', retrieved=[{'title': 'Other', 'text': 'Padding. ' * 8},
        {'title': 'Target', 'text': 'Supporting sentence.'}], budget=70) == 'observation_crop'


def test_visible_support_is_counted_even_when_a_different_document_contains_it():
    assert classify('Supporting sentence.', initial=[{'title': 'Other', 'text': 'Supporting sentence.'}]) == 'initially_visible'
    assert classify('Supporting sentence.', retrieved=[{'title': 'Other', 'text': 'Supporting sentence.'}]) == 'added_by_search'


def test_invalid_annotation_does_not_enter_fact_denominators():
    row = {'paragraphs': [{'title': 'Target', 'sentences': ['Only sentence.']}],
           'supporting_facts': [{'title': 'Target', 'sent_id': 1}]}
    assert fact_gaps(CharacterTokenizer(), row, [], [], {}, 100) is None

"""Causal training-query availability and real paired optimizer execution."""
import copy
import json
from pathlib import Path

import pytest

from posttrain.rl.grounded import curate, grounded_trace, literal
from posttrain.eval.metrics import exact_match
from posttrain.rl.trajectory import supervised_search_trace


class CharacterTokenizer:
    eos_token_id = pad_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i)

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content'] + '\nAssistant:'


def scenario():
    corpus = [{'doc_id': 'Alpha', 'title': 'Alpha', 'text': 'Alpha mentions Beta.'},
              {'doc_id': 'Beta', 'title': 'Beta', 'text': 'Beta mentions Gamma.'},
              {'doc_id': 'Gamma', 'title': 'Gamma', 'text': 'Gamma is in Rome.'},
              {'doc_id': 'Elsewhere', 'title': 'Elsewhere', 'text': 'Unrelated.'}]
    row = {'id': 'train', 'question': 'Where is Alpha?', 'answer': 'Rome',
        'gold_titles': ['Gamma', 'Beta'],
        'paragraphs': [{'title': d['title'], 'text': d['text'], 'sentences': [d['text']]} for d in corpus],
        'supporting_facts': [{'title': 'Beta', 'sent_id': 0}, {'title': 'Gamma', 'sent_id': 0}]}
    by_title = {d['title']: d for d in corpus}
    retrieve = lambda query: [{'title': query, 'text': by_title[query]['text']}]
    cfg = {'max_context': 1536, 'max_new_tokens': 96, 'max_searches': 2,
           'max_observation_tokens': 256, 'passage_tokens': 96, 'k': 1}
    return row, corpus, [corpus[0]], retrieve, cfg


def test_grounded_teacher_cannot_query_a_future_observation():
    row, corpus, initial, retrieve, cfg = scenario()
    tok = CharacterTokenizer()
    old = supervised_search_trace(tok, row, initial, retrieve, cfg)
    assert old.queries == ['Gamma', 'Beta']
    built, reason = grounded_trace(tok, row, initial, retrieve, corpus, cfg)
    assert reason == 'eligible'
    trace = built['trajectory']
    assert trace['queries'] == ['Beta', 'Gamma']
    for turn in trace['turns']:
        if turn['kind'] == 'search':
            query = turn['text'].removeprefix('<search>').removesuffix('</search>')
            assert literal(query, tok.decode(trace['input_ids'][:turn['start']]))
    assert [x['new_fact_indices'] for x in built['evidence_gains']] == [[0], [1]]
    mask = [0] * len(trace['input_ids'])
    for t in trace['turns']:
        mask[t['start']:t['end']] = [1] * (t['end'] - t['start'])
    assert mask == trace['action_mask']
    assert trace['input_ids'][-1] == tok.eos_token_id


def test_grounding_rejects_hidden_fact_and_gold_answer_queries():
    row, corpus, initial, retrieve, cfg = scenario()
    assert grounded_trace(CharacterTokenizer(), row, initial, retrieve, corpus,
                          {**cfg, 'max_observation_tokens': 34})[0] is None
    # An answer-derived query is forbidden even when its title is initially visible.
    answer_row = {**row, 'answer': 'Beta'}
    assert grounded_trace(CharacterTokenizer(), answer_row, initial, retrieve, corpus, cfg)[0] is None
    invalid = copy.deepcopy(row)
    invalid['supporting_facts'][0]['sent_id'] = 2
    assert grounded_trace(CharacterTokenizer(), invalid, initial, retrieve, corpus, cfg)[1] == 'invalid_support_annotation'


def test_curator_rejects_nontraining_teacher_ids():
    row, corpus, initial, retrieve, cfg = scenario()
    original = [{'id': 'dev', 'trajectory': {}}]
    with pytest.raises(ValueError, match='training-only'):
        curate(CharacterTokenizer(), [row], original, {'train': initial}, retrieve, corpus, cfg)
    assert literal('Beta', 'the BETA evidence')
    assert not literal('Beta', 'Betamax')


def test_decision_loss_has_exact_gradients_and_length_independent_mass():
    torch = pytest.importorskip('torch')
    from posttrain.rl.grounded import decision_index, loss_weights, supervised_loss
    row, corpus, initial, retrieve, cfg = scenario()
    tok = CharacterTokenizer()
    trace = supervised_search_trace(tok, row, initial, retrieve, cfg)
    index, weights = loss_weights(tok, trace, 0.5)
    assert index == 1  # '<' is shared; 's' versus 'a' is the decision token.
    assert weights[index] == 0.5
    assert sum(weights) == pytest.approx(1)
    values = torch.full((len(weights),), -2.0, requires_grad=True)
    loss, d, other = supervised_loss(values, index, weights)
    loss.backward()
    assert loss.item() == pytest.approx(2)
    assert torch.allclose(values.grad, -torch.tensor(weights))
    direct = copy.deepcopy(row)
    direct.update(gold_titles=['Alpha'], supporting_facts=[{'title': 'Alpha', 'sent_id': 0}])
    short = supervised_search_trace(tok, direct, initial, retrieve, cfg)
    j, short_weights = loss_weights(tok, short, 0.5)
    assert short_weights[j] == weights[index] and len(short_weights) < len(weights)
    _, control = loss_weights(tok, trace)
    assert all(v == 1 / len(control) for v in control)
    trace.input_ids[trace.turns[0]['start']] = 999
    with pytest.raises(ValueError, match='tokenization'):
        decision_index(tok, trace)


def test_first_decision_accepts_a_bpe_merge_after_the_decision_token():
    from posttrain.rl.grounded import decision_index
    from posttrain.rl.trajectory import Trajectory

    class BoundaryTokenizer(CharacterTokenizer):
        def encode(self, text, **kwargs):
            # Real Qwen example: '<search>Larry...' has a merged '>L' token,
            # while the canonical '<search>' has a separate '>' token.
            return [100000 if c == '\u2603' else ord(c) for c in text.replace('>L', '\u2603')]

    tok = BoundaryTokenizer()
    text = '<search>Larry Tanenbaum</search>'
    ids = tok.encode(text)
    trace = Trajectory([0] + ids, [0] + [1] * len(ids),
        turns=[{'start': 1, 'end': len(ids) + 1, 'kind': 'search', 'text': text}])
    assert decision_index(tok, trace) == 1


@pytest.mark.parametrize('steps,decision,fresh', [(2, False, False), (32, False, False),
    (2, True, False), (4, False, True), (4, False, 'census_only')])
def test_real_paired_sft_update_reload_and_tamper_detection(tmp_path, steps, decision, fresh, monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from posttrain.rl.diagnose import episode
    from posttrain.rl.grounded import run, review
    from posttrain.rl.repair import adapter_state, fingerprint, load_model, state_hash

    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = tmp_path / 'base'
    vocab = {'[UNK]': 0, '[PAD]': 1, '[EOS]': 2, **{chr(i): i - 29 for i in range(32, 127)}}
    vocab['\n'] = len(vocab)
    backend = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.Split('', behavior='isolated')
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
    tok.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tok.save_pretrained(base)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_embd=16, n_layer=1, n_head=2,
        n_positions=1536, bos_token_id=None, eos_token_id=2, pad_token_id=1)).save_pretrained(base)
    row, corpus, initial, retrieve, cfg = scenario()
    cfg = {**json.loads(Path('configs/hotpot_repair.json').read_text()), **cfg,
        'model_id': str(base), 'lora_targets': ['c_attn'], 'lora_r': 2, 'ablation_steps': steps,
        'max_ablation_seconds': 120, 'warmstart_lr': 0.001, 'source_hash': 'tiny-test'}
    if decision:
        cfg['first_decision_mass'] = 0.5
    if fresh:
        cfg.update(fresh_corrections=True, starting_adapter_name='weighted',
                   min_corrections_per_kind=2 if fresh == 'census_only' else 1)
        from posttrain.rl import trajectory
        def scripted(model, tokenizer, history, max_new_tokens, **kwargs):
            # Retain actual model training/backward/reloads, with deterministic
            # failed source actions so both correction categories are exercised.
            text = tok.decode(history, skip_special_tokens=True)
            output = '<search>Beta</search>' if '<search>' not in text.split('Question:')[-1] else '<answer>wrong</answer>'
            return tok.encode(output, add_special_tokens=False), output, 'tag'
        monkeypatch.setattr(trajectory, 'sample_turn', scripted)
    model, tok = load_model(cfg)
    input_dir = tmp_path / 'input'
    model.save_pretrained(input_dir)
    import hashlib
    file_spec = lambda name: {'filename': name, 'sha256': hashlib.sha256((input_dir / name).read_bytes()).hexdigest()}
    spec = {'name': 'weighted' if fresh else 'sft128', 'state_hash': state_hash(adapter_state(model)),
        'weights': file_spec('adapter_model.safetensors'), 'adapter_config': file_spec('adapter_config.json')}
    dev = {**row, 'id': 'dev', 'question': 'Alpha where?'}
    packs = {'train': initial, 'dev': initial}
    old = supervised_search_trace(tok, row, initial, retrieve, cfg)
    originals = [{'id': 'train', 'trajectory': old.to_dict()}]
    study = curate(tok, [row], originals, packs, retrieve, corpus, cfg)
    cache = {d['title']: retrieve(d['title']) for d in corpus}
    study.update(original_demonstrations=originals, training_query_cache=cache)
    training = [row]
    if fresh:
        complete = {**row, 'id': 'complete', 'question': 'Where is Gamma?'}
        training.append(complete)
        packs['complete'] = corpus[:3]
        originals.append({'id': complete['id'], 'trajectory': supervised_search_trace(tok, complete,
            packs['complete'], retrieve, cfg).to_dict()})
        study = curate(tok, training, originals, packs, retrieve, corpus, cfg)
        study.update(original_demonstrations=originals, training_query_cache=cache)
    parent = episode(model, tok, dev, initial, retrieve, corpus, cfg, 'natural')
    data = {'train': training, 'dev': [dev], 'corpus': corpus, 'excluded_ids': ['reserved'],
        'reserved_audit_ids': [], 'data_hash': fingerprint(training + [dev]), 'grounded_ablation': study,
        'diagnostic_parent': {'config': cfg, 'source_hash': 'parent', 'adapters': [spec],
            'evidence_packs': packs, 'evaluations': {spec['name']: [parent]}}}
    root = tmp_path / 'results'
    result = run(cfg, root, ['reserved'], prepared_data=data, input_root=input_dir)
    if fresh == 'census_only':
        assert not result['census_only']['ready']
        audited = review(root, expected_source_hash='tiny-test')
        assert audited['census_only'] and audited['training_updates'] == 0
        assert not (root / 'ordinary').exists() and not (root / 'baseline.json').exists()
        return
    a, b = ('ordinary', 'search_continuation') if fresh else ('token_mean', 'decision') if decision else ('original', 'grounded')
    assert result[a]['updates'] == result[b]['updates'] == steps
    assert result[a]['initial_hash'] == result[b]['initial_hash'] == spec['state_hash']
    assert result[a]['final_hash'] != result[b]['final_hash']
    audited = review(root, expected_source_hash='tiny-test')
    assert audited['equal_question_order_and_updates']
    assert audited['changed_training_updates'] == steps
    if decision:
        assert audited['identical_training_token_sequences']
        assert set(audited['tag_probes']) == {'baseline', 'token_mean', 'decision'}
        log_path = root / b / 'updates.jsonl'
        lines = [json.loads(l) for l in log_path.read_text().splitlines()]
        lines[0]['decision_weight'] = 0.01
        log_path.write_text('\n'.join(json.dumps(l) for l in lines))
        with pytest.raises(ValueError, match='loss allocation'):
            review(root)
        lines[0]['decision_weight'] = 0.5
        log_path.write_text('\n'.join(json.dumps(l) for l in lines))
    if steps == 32:
        for arm in ['original', 'grounded']:
            assert (root / arm / 'partial_adapter/adapter_model.safetensors').exists()
            assert json.loads((root / arm / 'partial.json').read_text())['updates'] == 32
    assert not audited['final_test_loaded']
    if fresh:
        assert set(audited['arms']) == {'ordinary', 'answer_repair', 'search_continuation'}
        assert audited['curation']['selected_categories'] == {'search_continuation': 1, 'answer_repair': 1}
        assert audited['arms']['search_continuation']['changed_training_updates'] == 2
        census_path = root / 'training_rollouts.json'
        census = json.loads(census_path.read_text())
        census[0]['em'] = 99
        census_path.write_text(json.dumps(census))
        with pytest.raises(ValueError, match='rollout record differs|freeze differs'):
            review(root)
        census[0]['em'] = exact_match(census[0]['prediction'], census[0]['gold'])
        census_path.write_text(json.dumps(census))
    prediction_path = root / (b + '_after.json')
    scores = json.loads(prediction_path.read_text())
    scores[0]['em'] = 99
    prediction_path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match='scores differ'):
        review(root)
    scores[0]['em'] = exact_match(scores[0]['prediction'], scores[0]['gold'])
    prediction_path.write_text(json.dumps(scores))
    state_path = root / b / 'training_state.pt'
    saved = torch.load(state_path, weights_only=True)
    saved['updates'] += 1
    torch.save(saved, state_path)
    with pytest.raises(ValueError, match='optimizer step counts'):
        review(root)

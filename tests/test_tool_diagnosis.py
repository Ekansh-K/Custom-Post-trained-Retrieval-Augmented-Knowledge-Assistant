import hashlib
import json
from pathlib import Path

import pytest

from posttrain.rl.diagnose import distractors, episode, matched_observation, oracle_pack
from posttrain.rl.trajectory import observation_ids


class CharacterTokenizer:
    eos_token_id = pad_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i)

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]['content'] + '\nAssistant:'


@pytest.mark.parametrize('kind', ['natural', 'concise'])
def test_evidence_control_changes_only_after_the_search(monkeypatch, kind):
    from posttrain.rl import trajectory

    tok = CharacterTokenizer()
    real = {'doc_id': 'Target', 'title': 'Target', 'text': 'ORIGINAL_TRUTH'}
    irrelevant = {'doc_id': 'Elsewhere', 'title': 'Elsewhere', 'text': 'IRRELEVANT_FILLER'}
    row = {'id': 'q1', 'question': 'Which?', 'answer': 'yes',
           'paragraphs': [{'title': 'Target', 'sentences': ['ORIGINAL_TRUTH']}],
           'supporting_facts': [{'title': 'Target', 'sent_id': 0}]}

    def turn(model, tokenizer, history, max_new_tokens, **kwargs):
        text = tok.decode(history).split('Assistant:', 1)[1]
        if '<search>' not in text:
            output = '<search>Target</search>'
        else:
            output = '<answer>yes</answer>' if 'ORIGINAL_TRUTH' in text else '<answer>no</answer>'
        return tok.encode(output), output, 'tag'

    monkeypatch.setattr(trajectory, 'sample_turn', turn)
    cfg = {'max_context': 2000, 'max_new_tokens': 128, 'max_observation_tokens': 80,
           'max_searches': 2, 'k': 1, 'passage_tokens': 96}
    a = episode(None, tok, row, [], lambda q: [real], [real, irrelevant], cfg, kind)
    b = episode(None, tok, row, [], lambda q: [real], [real, irrelevant], cfg,
                'concise_distractor' if kind == 'concise' else 'distractor')
    assert a['em'] == 1 and b['em'] == 0
    assert a['all_support_visible'] and not b['all_support_visible']
    end = a['trajectory']['turns'][0]['end']
    assert a['trajectory']['input_ids'][:end] == b['trajectory']['input_ids'][:end]
    assert len(a['observations'][0]['used_ids']) == len(b['observations'][0]['used_ids'])
    for result in [a, b]:
        first, second = result['trajectory']['turns']
        assert not any(result['trajectory']['action_mask'][first['end']:second['start']])
    if kind == 'concise':
        from posttrain.rl.diagnose import prompt_outcomes
        report = prompt_outcomes({'natural': [a], 'concise': [a], 'distractor': [b],
            'concise_distractor': [b]}, {'dev': [row],
                'diagnostic_parent': {'evidence_packs': {'q1': []}}}, tok)
        condition = report['conditions']['concise']
        assert condition['real_minus_distractor']['delta'] == 1
        assert condition['questions_adding_support'] == condition['questions_completing_support'] == 1
        assert condition['query_fact_gains'][0]['added_facts'] == 1


@pytest.mark.parametrize('body', ['x', 'some much longer observation text ' * 8])
def test_matched_control_keeps_exact_budget_and_delimiters(body):
    tok = CharacterTokenizer()
    real = observation_ids(tok, [{'title': 'Real', 'text': body}], 100)
    used = matched_observation(tok, [{'title': 'Other', 'text': 'a'}], real)
    assert len(used) == len(real)
    assert tok.decode(used).startswith('<information>\n')
    assert tok.decode(used).endswith('\n</information>\n')
    assert 'Real' not in tok.decode(used)


def test_oracle_uses_fact_sentences_without_injecting_the_answer():
    row = {'answer': 'DO_NOT_INJECT', 'paragraphs': [{'title': 'A', 'sentences': ['first', 'support']}],
           'supporting_facts': [{'title': 'A', 'sent_id': 1}, {'title': 'A', 'sent_id': 1}]}
    assert oracle_pack(row) == [{'title': 'A', 'text': 'support'}]
    corpus = [{'title': str(i)} for i in range(5)]
    assert distractors(corpus, 'q', 'query', {'0'}, 3) == distractors(corpus, 'q', 'query', {'0'}, 3)
    assert all(p['title'] != '0' for p in distractors(corpus, 'q', 'query', {'0'}, 3))


def test_invalid_support_sentence_is_ineligible_for_oracle_only():
    from posttrain.rl.diagnose import support_visible

    row = {'id': 'invalid', 'answer': 'yes',
        'paragraphs': [{'title': 'Minoru Suzuki', 'sentences': ['first', 'second']}],
        'supporting_facts': [{'title': 'Minoru Suzuki', 'sent_id': 2}]}
    assert oracle_pack(row) is None
    assert not support_visible(row, [{'title': 'Minoru Suzuki', 'text': 'first second'}], [], CharacterTokenizer())


def test_teacher_audit_excludes_the_query_itself_and_rejects_dev_ids():
    import importlib.util

    spec = importlib.util.spec_from_file_location('opportunity', 'scripts/diag_search_opportunity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok = CharacterTokenizer()
    prefix = tok.encode('Who wrote it?')
    trace = {'id': 'train', 'trajectory': {'input_ids': prefix + tok.encode('<search>Hidden</search>'),
        'queries': ['Hidden'], 'turns': [{'kind': 'search', 'start': len(prefix)}]}}
    result = module.teacher_query_diagnostics(tok, [trace], [{'id': 'train', 'answer': 'Hidden'}])
    assert result['query_not_literal_in_prior_context'] == 1
    assert result['query_equals_gold_answer'] == 1
    with pytest.raises(ValueError, match='training traces only'):
        module.teacher_query_diagnostics(tok, [trace], [{'id': 'dev', 'answer': 'Hidden'}])


@pytest.mark.parametrize('reader_mode', [False, True, 'prompt'])
def test_real_frozen_model_diagnostic_and_raw_score_review(tmp_path, reader_mode, monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('peft')
    pytest.importorskip('bm25s')
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from posttrain.rl.diagnose import run, review
    from posttrain.rl.repair import adapter_state, fingerprint, load_model, make_environment, state_hash

    torch.set_num_threads(1)
    torch.manual_seed(42)
    base_dir = tmp_path / 'base'
    backend = Tokenizer(models.WordLevel({'[UNK]': 0, '[PAD]': 1, '[EOS]': 2, 'yes': 3, 'no': 4}, unk_token='[UNK]'))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', pad_token='[PAD]', eos_token='[EOS]')
    tok.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tok.save_pretrained(base_dir)
    GPT2LMHeadModel(GPT2Config(vocab_size=5, n_embd=16, n_layer=1, n_head=2, n_positions=256,
        bos_token_id=None, eos_token_id=2, pad_token_id=1)).save_pretrained(base_dir)
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg.update(model_id=str(base_dir), max_context=256, max_prompt_tokens=256, max_new_tokens=4,
        max_observation_tokens=32, passage_tokens=8, k=1, lora_r=2, lora_targets=['c_attn'],
        train_probe_rows=1, max_diagnostic_seconds=30, source_hash='local-test', train_rows=1, dev_rows=2)
    if reader_mode:
        cfg.update(reader_comparison=True, reader_references=['test'], train_probe_rows=0)
        if reader_mode == 'prompt':
            cfg.update(reader_comparison=False, prompt_comparison=True)
        from posttrain.rl import diagnose
        def forbidden(*args, **kwargs):
            raise AssertionError('Reader comparison must not run tag probes or optimizer updates')
        monkeypatch.setattr(diagnose, 'tag_probe', forbidden)
        monkeypatch.setattr(torch.optim, 'AdamW', forbidden)
    row = {'id': 'train', 'question': 'Ada yes?', 'answer': 'yes', 'gold_titles': ['Ada'],
           'paragraphs': [{'title': 'Ada', 'sentences': ['yes'], 'text': 'yes'}],
           'supporting_facts': [{'title': 'Ada', 'sent_id': 0}]}
    data = {'train': [row], 'dev': [{**row, 'id': 'dev', 'question': 'Ada no?'},
        {**row, 'id': 'dev-invalid', 'question': 'Ada fact?',
         'supporting_facts': [{'title': 'Ada', 'sent_id': 1}]}],
        'corpus': [{'doc_id': 'Ada', 'title': 'Ada', 'text': 'yes'},
                   {'doc_id': 'Other', 'title': 'Other', 'text': 'no'}],
        'reserved_audit_ids': [], 'excluded_ids': ['reserved']}
    data['data_hash'] = fingerprint(data['train'] + data['dev'])
    model, tok = load_model(cfg)
    retrieve, packs = make_environment(data, cfg, tok)
    parents = [episode(model, tok, r, packs[r['id']], retrieve, data['corpus'], cfg, 'natural') for r in data['dev']]
    assert all(not p['trajectory']['queries'] for p in parents)
    model.save_pretrained(tmp_path / 'input')
    def file_spec(filename):
        path = tmp_path / 'input' / filename
        return {'filename': filename, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    spec = {'name': 'test', 'weights': file_spec('adapter_model.safetensors'),
            'adapter_config': file_spec('adapter_config.json'), 'state_hash': state_hash(adapter_state(model))}
    data['diagnostic_parent'] = {'source_hash': 'test-parent', 'config': cfg, 'evidence_packs': packs,
        'evaluations': {'test': parents}, 'adapters': [spec]}
    if reader_mode:
        data['diagnostic_parent']['adapters'].append({**spec, 'name': 'comparison'})
        data['diagnostic_parent']['evaluations']['comparison'] = parents
    output = tmp_path / 'results'
    result = run(cfg, output, ['reserved'], prepared_data=data, input_root=tmp_path / 'input')
    assert result['test']['training_updates'] == 0
    audit = review(output, expected_source_hash='local-test')
    assert audit['checkpoints']['test']['parent_replay_exact']
    if reader_mode == 'prompt':
        assert audit['shared_production_inputs_verified'] and not audit['shared_reader_inputs_verified']
        assert audit['checkpoints']['test']['conditions']['natural']['n'] == 2
        assert audit['checkpoints']['test']['conditions']['concise']['coverage_eligible'] == 1
        assert not (output / 'test/reader_gold.json').exists()
        assert not (output / 'test/tag_probes.json').exists()
        assert not (output / 'test/oracle_eligibility.json').exists()
        plan_path = output / 'prompt_plan.json'
        plan = json.loads(plan_path.read_text()); saved_plan = plan_path.read_text()
        plan[0]['prompts']['concise'][0] += 1
        plan_path.write_text(json.dumps(plan))
        with pytest.raises(ValueError, match='prompt plan differs'):
            review(output)
        plan_path.write_text(saved_plan)
        cache_path = output / 'frozen_query_cache.json'
        saved_cache = cache_path.read_text()
        cache_path.write_text(json.dumps({'yes': ['Other']}))
        with pytest.raises(ValueError, match='BM25 scores'):
            review(output)
        cache_path.write_text(saved_cache)
        concise_path = output / 'test/concise.json'
        saved_concise = concise_path.read_text()
        concise_rows = json.loads(saved_concise)
        concise_rows[0]['trajectory']['action_mask'][0] = 1
        concise_path.write_text(json.dumps(concise_rows))
        with pytest.raises(ValueError, match='action mask or budget'):
            review(output)
        concise_path.write_text(saved_concise)
        concise_rows = json.loads(saved_concise)
        concise_rows[0]['trajectory']['stop_reason'] = 'unverified_reason'
        concise_path.write_text(json.dumps(concise_rows))
        with pytest.raises(ValueError, match='stop reason differs'):
            review(output)
        concise_path.write_text(saved_concise)
        (output / 'training_state.pt').write_bytes(b'forbidden')
        with pytest.raises(ValueError, match='optimizer updates or artifacts'):
            review(output)
        (output / 'training_state.pt').unlink()
    else:
        assert audit['checkpoints']['test']['evaluations']['natural']['n'] == 2
        assert audit['checkpoints']['test']['evaluations']['reader_gold']['n'] == 1
        assert audit['checkpoints']['test']['oracle_eligibility']['invalid_support_annotation'] == 1
    assert not list(output.rglob('training_state.pt'))
    if reader_mode is True:
        assert audit['shared_reader_inputs_verified']
        assert audit['reader_comparisons']['between_checkpoints']['comparison_minus_test']['reader_fixed']['delta'] == 0
        assert not (output / 'test/tag_probes.json').exists()
        assert not (output / 'test/distractor.json').exists()
        plan_path = output / 'reader_plan.json'
        plan = json.loads(plan_path.read_text())
        original = plan_path.read_text()
        plan[0]['prompts']['reader_fixed']['input_ids'][0] += 1
        plan_path.write_text(json.dumps(plan))
        with pytest.raises(ValueError, match='prompt plan differs'):
            review(output)
        plan_path.write_text(original)
        score_path = output / 'test/reader_fixed.json'
        saved = score_path.read_text()
        reader_rows = json.loads(saved)
        reader_rows[0]['trajectory']['queries'] = ['forbidden']
        score_path.write_text(json.dumps(reader_rows))
        with pytest.raises(ValueError, match='reader-only arm executed a tool'):
            review(output)
        score_path.write_text(saved)
    scores = json.loads((output / 'test/natural.json').read_text())
    scores[0]['em'] = 99
    (output / 'test/natural.json').write_text(json.dumps(scores))
    with pytest.raises(ValueError, match='scores differ'):
        review(output)


def test_reader_retention_contrasts_use_paired_oracle_denominators():
    from posttrain.rl.diagnose import reader_comparisons
    valid = {'id': 'valid', 'question': 'Which?', 'answer': 'yes',
        'paragraphs': [{'title': 'A', 'sentences': ['support']}],
        'supporting_facts': [{'title': 'A', 'sent_id': 0}]}
    invalid = {**valid, 'id': 'invalid', 'supporting_facts': [{'title': 'A', 'sent_id': 1}]}
    data = {'dev': [valid, invalid], 'diagnostic_parent': {'evidence_packs': {'valid': [], 'invalid': []}}}
    outputs = {
        'reference': {'reader_fixed': [{'id': 'valid', 'em': 0}, {'id': 'invalid', 'em': 1}],
                      'reader_gold': [{'id': 'valid', 'em': 1}]},
        'new': {'reader_fixed': [{'id': 'valid', 'em': 1}, {'id': 'invalid', 'em': 0}],
                'reader_gold': [{'id': 'valid', 'em': 0}]}}
    result = reader_comparisons(outputs, data, CharacterTokenizer(), {'reader_references': ['reference']})
    contrast = result['between_checkpoints']['new_minus_reference']
    assert contrast['reader_fixed']['n'] == 2 and contrast['reader_fixed']['delta'] == 0
    assert contrast['reader_fixed']['gained_ids'] == ['valid'] and contrast['reader_fixed']['lost_ids'] == ['invalid']
    assert contrast['reader_gold']['n'] == 1 and contrast['reader_gold']['delta'] == -1
    within = result['within_checkpoints']['reference']
    assert within['gold_minus_fixed']['delta'] == 1 and within['gold_minus_fixed']['n'] == 1
    assert within['initial_support_complete_False']['reader_fixed']['n'] == 1


def test_concise_prompt_preserves_production_tools_and_evidence():
    from posttrain.rl.trajectory import CONCISE_ANSWER_REQUIREMENT, search_prompt
    pack = [{'title': 'A', 'text': 'Evidence body'}]
    production = search_prompt('Which?', pack)
    concise = search_prompt('Which?', pack, concise_answer=True)
    instruction, context = production.split('\n\n', 1)
    assert concise == instruction + ' ' + CONCISE_ANSWER_REQUIREMENT + '\n\n' + context
    assert 'You may reason before acting.' in concise
    assert '<search>query</search> and wait for the results.' in concise
    assert production == ('Answer the question using the evidence. You may reason before acting. '
        'To find more evidence, write <search>query</search> and wait for the results. '
        'Finish with <answer>short answer</answer>.\n\n'
        '<information>\nTitle: A\nEvidence body\n</information>\n\nQuestion: Which?')


def test_prompt_plan_uses_no_answers_or_support_annotations():
    from posttrain.rl.diagnose import prompt_plan
    data = {'dev': [{'id': 'q', 'question': 'Which?'}],
        'diagnostic_parent': {'evidence_packs': {'q': []}}}
    cfg = {'max_prompt_tokens': 2000, 'max_context': 2000}
    plan = prompt_plan(CharacterTokenizer(), data, cfg)
    data['dev'][0].update(answer='SECRET', supporting_facts=[{'invalid': 'annotation'}])
    assert prompt_plan(CharacterTokenizer(), data, cfg) == plan

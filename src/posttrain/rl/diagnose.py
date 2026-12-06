"""Frozen-weight tests of search decisions, returned evidence, and reader capacity."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

from posttrain.eval.metrics import exact_match, normalize_answer, paired_bootstrap_delta, token_f1
from posttrain.generate.run import _render_prompt
from posttrain.rl.repair import (
    adapter_state, fingerprint, frozen_weights, load_model, make_environment, state_hash, write_json,
)
from posttrain.rl.trajectory import Trajectory, action_logprobs, observation, observation_ids, rollout, search_prompt


def checked_input(root: Path, spec: dict) -> Path:
    matches = list(root.rglob(spec['filename']))
    if len(matches) != 1 or hashlib.sha256(matches[0].read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError('Missing or changed diagnostic input: ' + spec['filename'])
    return matches[0]


def distractors(corpus, question_id, query, excluded, k):
    """Choose unrelated candidates without consulting questions' answer labels."""
    start = int(hashlib.sha256((question_id + '\n' + query).encode()).hexdigest(), 16) % len(corpus)
    chosen = []
    for offset in range(len(corpus)):
        doc = corpus[(start + offset) % len(corpus)]
        if doc['title'] not in excluded:
            chosen.append(doc)
        if len(chosen) == k:
            return chosen
    raise ValueError('Not enough separate documents for a distraction control')


def matched_observation(tok, passages, real_ids):
    """Replace the body while keeping the exact observation length and delimiters."""
    opening = tok.encode('<information>\n', add_special_tokens=False)
    closing = tok.encode('\n</information>\n', add_special_tokens=False)
    if real_ids[:len(opening)] != opening or real_ids[-len(closing):] != closing:
        raise ValueError('Cannot match an observation without its delimiters')
    size = len(real_ids) - len(opening) - len(closing)
    body = tok.encode('\n\n'.join(f"Title: {p['title']}\n{p['text']}" for p in passages), add_special_tokens=False)
    if size and not body:
        raise ValueError('Empty distraction body')
    if not size:
        return opening + closing
    repeats = (size + len(body) - 1) // len(body)
    return opening + (body * repeats)[:size] + closing


def oracle_pack(row):
    """Use labeled supporting sentences, never a separately injected gold answer."""
    paragraphs = {p['title']: p for p in row['paragraphs']}
    selected = {}
    if not row['supporting_facts']:
        return None
    for fact in row['supporting_facts']:
        if not 0 <= fact['sent_id'] < len(paragraphs.get(fact['title'], {}).get('sentences', [])):
            return None
        selected.setdefault(fact['title'], []).append(fact['sent_id'])
    return [{'title': title, 'text': ' '.join(paragraphs[title]['sentences'][i] for i in dict.fromkeys(indices))}
            for title, indices in selected.items()]


def oracle_case(tok, row, cfg):
    pack = oracle_pack(row)
    if pack is None:
        return None, 'invalid_support_annotation'
    prompt = _render_prompt(tok, tok, search_prompt(row['question'], pack, search=False))
    if len(tok.encode(prompt, add_special_tokens=False)) > cfg['max_prompt_tokens']:
        return None, 'prompt_budget'
    return pack, 'eligible'


def crop_passages(tok, passages, limit):
    return [{'title': p['title'], 'text': tok.decode(tok.encode(p['text'], add_special_tokens=False)[:limit],
                                                    skip_special_tokens=True)} for p in passages]


def support_visible(row, initial, observations, tok):
    if oracle_pack(row) is None:
        return False
    visible = normalize_answer(observation(initial) + '\n'.join(tok.decode(x['used_ids'], skip_special_tokens=True)
                                                                       for x in observations))
    paragraphs = {p['title']: p for p in row['paragraphs']}
    return all(normalize_answer(paragraphs[f['title']]['sentences'][f['sent_id']]) in visible
               for f in row['supporting_facts'])


def tag_probe(model, tok, question, passages):
    import torch

    prefix = tok.encode(_render_prompt(tok, tok, search_prompt(question, passages)), add_special_tokens=False)
    result = {}
    with torch.no_grad():
        for name in ['search', 'answer']:
            ids = tok.encode('<' + name + '>', add_special_tokens=False)
            trace = Trajectory(prefix + ids, [0] * len(prefix) + [1] * len(ids))
            values = action_logprobs(model, trace).cpu().tolist()
            result[name] = {'token_ids': ids, 'logprobs': values, 'logp': sum(values)}
    result['log_odds_search_over_answer'] = result['search']['logp'] - result['answer']['logp']
    return result


def frozen_retrieval(parent, corpus, tok, cfg, fallback):
    """Preserve the parent's tie choices for previously executed queries."""
    by_title = {p['title']: p for p in corpus}
    cache = {}
    for rows in parent['evaluations'].values():
        for row in rows:
            ep = row['trajectory']
            for i, query in enumerate(ep['queries']):
                titles = ep['retrieved_titles'][i * cfg['k']:(i + 1) * cfg['k']]
                if query in cache and cache[query] != titles:
                    raise ValueError('Parent has inconsistent retrieval for one query')
                cache[query] = titles

    def retrieve(query):
        if query not in cache:
            passages = fallback(query)
            if not cfg.get('prompt_comparison'):
                return passages
            cache[query] = [p['title'] for p in passages]
        return crop_passages(tok, [by_title[title] for title in cache[query]], cfg['passage_tokens'])
    return retrieve, cache


def episode(model, tok, row, initial, retrieve, corpus, cfg, kind, *, sample=False):
    ledger = []
    pending = {}

    def get(query):
        real = retrieve(query)
        used = real
        if kind.endswith('distractor'):
            used = crop_passages(tok, distractors(corpus, row['id'], query,
                {p['title'] for p in real + initial}, cfg['k']), cfg['passage_tokens'])
        pending.update(query=query, real=real, used=used)
        return used

    def observe(tokenizer, passages, budget):
        real_ids = observation_ids(tokenizer, pending['real'], budget)
        used_ids = matched_observation(tokenizer, passages, real_ids) if kind.endswith('distractor') else real_ids
        ledger.append({'query': pending['query'], 'real_titles': [p['title'] for p in pending['real']],
            'used_titles': [p['title'] for p in passages], 'real_ids': real_ids, 'used_ids': used_ids})
        return used_ids

    reader = kind.startswith('reader_')
    ep = rollout(model, tok, row['question'], initial, get, max_context=cfg['max_context'],
        max_new_tokens=cfg['max_new_tokens'], max_observation_tokens=cfg['max_observation_tokens'],
        max_searches=0 if reader else cfg['max_searches'], search=not reader, sample=sample, observation_fn=observe,
        concise_answer=kind.startswith('concise'))
    return {'id': row['id'], 'gold': row['answer'], 'prediction': ep.final_answer,
        'em': exact_match(ep.final_answer, row['answer']), 'f1': token_f1(ep.final_answer, row['answer']),
        'trajectory': ep.to_dict(), 'observations': ledger,
        'support_annotation_valid': oracle_pack(row) is not None,
        'all_support_visible': support_visible(row, initial, ledger, tok)}


def reader_plan(tok, data, cfg):
    """Freeze actual reader prompt tokens and oracle eligibility for every dev ID."""
    plan = []
    for row in data['dev']:
        fixed = data['diagnostic_parent']['evidence_packs'][row['id']]
        gold, reason = oracle_case(tok, row, cfg)
        prompts = {}
        for name, pack in [('reader_fixed', fixed), ('reader_gold', gold)]:
            if pack is None:
                continue
            ids = tok.encode(_render_prompt(tok, tok, search_prompt(row['question'], pack, search=False)),
                             add_special_tokens=False)
            if len(ids) > cfg['max_prompt_tokens'] or len(ids) >= cfg['max_context']:
                raise ValueError('Shared reader prompt exceeds frozen budget')
            prompts[name] = {'evidence_hash': fingerprint(pack), 'input_ids': ids}
        plan.append({'id': row['id'], 'oracle_eligible': gold is not None,
            'oracle_reason': reason, 'prompts': prompts})
    return plan


def prediction_kinds(cfg):
    if cfg.get('prompt_comparison'):
        return ['natural', 'distractor', 'concise', 'concise_distractor']
    return ['natural', 'reader_fixed', 'reader_gold'] if cfg.get('reader_comparison') else [
        'natural', 'distractor', 'reader_fixed', 'reader_gold']


def prompt_plan(tok, data, cfg):
    """Freeze two production-tool prompts before generating any new output."""
    plan = []
    for row in data['dev']:
        pack = data['diagnostic_parent']['evidence_packs'][row['id']]
        prompts = {}
        for kind in ['natural', 'concise']:
            ids = tok.encode(_render_prompt(tok, tok, search_prompt(row['question'], pack,
                concise_answer=kind == 'concise')), add_special_tokens=False)
            if len(ids) > cfg['max_prompt_tokens'] or len(ids) >= cfg['max_context']:
                raise ValueError('Production prompt comparison exceeds frozen budget')
            prompts[kind] = ids
        plan.append({'id': row['id'], 'evidence_hash': fingerprint(pack), 'prompts': prompts})
    return plan


def run(cfg, output, excluded_ids, *, prepared_data=None, input_root='/kaggle/input'):
    import importlib.metadata
    import torch
    from safetensors.torch import load_file

    if prepared_data is None:
        raise ValueError('Diagnosis requires the exact prepared parent data')
    data = prepared_data
    parent = data['diagnostic_parent']
    minimal = cfg.get('reader_comparison') or cfg.get('prompt_comparison')
    for key in ['model_id', 'model_revision', 'lora_r', 'max_context', 'max_new_tokens',
                'max_prompt_tokens', 'max_observation_tokens', 'max_searches', 'passage_tokens', 'k']:
        if cfg[key] != parent['config'][key]:
            raise ValueError('Diagnostic setting differs from the parent: ' + key)
    used_ids = {r['id'] for r in data['train'] + data['dev']}
    if used_ids & (set(excluded_ids) | set(data['reserved_audit_ids'])):
        raise ValueError('Diagnostic data overlaps a reserved split')
    if fingerprint(data['train'] + data['dev']) != data['data_hash']:
        raise ValueError('Diagnostic data hash differs')
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'manifest.json').exists():
        raise FileExistsError('Refusing to overwrite an existing diagnosis')
    versions = {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'peft', 'bm25s', 'numpy', 'tokenizers']}
    write_json(destination / 'manifest.json', {'config': cfg, 'versions': versions,
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
        'parent_source_hash': parent['source_hash'], 'training_updates': 0, 'final_test_loaded': False})
    write_json(destination / 'data.json', data)
    model, tok = load_model({**cfg, 'adapter': None})
    tok.save_pretrained(destination / 'tokenizer')
    if cfg.get('reader_comparison'):
        write_json(destination / 'reader_plan.json', reader_plan(tok, data, cfg))
    if cfg.get('prompt_comparison'):
        write_json(destination / 'prompt_plan.json', prompt_plan(tok, data, cfg))
    fallback, _ = make_environment(data, cfg, tok)
    packs = parent['evidence_packs']
    retrieve, cache = frozen_retrieval(parent, data['corpus'], tok, cfg, fallback)
    write_json(destination / 'frozen_query_cache.json', cache)
    started = time.monotonic()
    results = {}
    for spec in parent['adapters']:
        if time.monotonic() - started > cfg['max_diagnostic_seconds']:
            raise TimeoutError('Diagnostic compute budget exhausted between checkpoints')
        arm = destination / spec['name']
        arm.mkdir()
        weight_file = checked_input(Path(input_root), spec['weights'])
        config_file = checked_input(Path(input_root), spec['adapter_config'])
        adapter_config = json.loads(config_file.read_text())
        targets = cfg.get('lora_targets', ['q_proj', 'k_proj', 'v_proj', 'o_proj'])
        if (adapter_config['r'] != cfg['lora_r'] or adapter_config['base_model_name_or_path'] != cfg['model_id']
                or adapter_config['lora_alpha'] != 2 * cfg['lora_r']
                or sorted(adapter_config['target_modules']) != sorted(targets)):
            raise ValueError('Adapter architecture differs from the frozen base')
        raw = load_file(weight_file)
        state = {k.replace('.lora_A.', '.lora_A.default.').replace('.lora_B.', '.lora_B.default.'): v for k, v in raw.items()}
        if set(state) != set(adapter_state(model)):
            raise ValueError('Diagnostic adapter parameters differ')
        if state_hash(state) != spec['state_hash']:
            raise ValueError('Diagnostic adapter state hash differs')
        shutil.copyfile(weight_file, arm / 'adapter_model.safetensors')
        with frozen_weights(model, state):
            before = state_hash(adapter_state(model))
            predictions = {kind: [] for kind in prediction_kinds(cfg)}
            probes = []
            oracle_eligibility = []
            reference = {r['id']: r for r in parent['evaluations'][spec['name']]}
            for i, row in enumerate(data['dev']):
                if time.monotonic() - started > cfg['max_diagnostic_seconds']:
                    raise TimeoutError('Diagnostic compute budget exhausted between questions')
                initial = packs[row['id']]
                real = episode(model, tok, row, initial, retrieve, data['corpus'], cfg, 'natural')
                real['parent_replay_equal'] = real['trajectory']['input_ids'] == reference[row['id']]['trajectory']['input_ids']
                if not real['parent_replay_equal']:
                    write_json(arm / 'replay_failure.json', {'current': real, 'parent': reference[row['id']]})
                    raise RuntimeError('Natural diagnostic replay differs from the parent checkpoint')
                predictions['natural'].append(real)
                if 'distractor' in predictions and real['trajectory']['queries']:
                    control = episode(model, tok, row, initial, retrieve, data['corpus'], cfg, 'distractor')
                    a, b = real['trajectory']['turns'][0], control['trajectory']['turns'][0]
                    if real['trajectory']['input_ids'][:a['end']] != control['trajectory']['input_ids'][:b['end']]:
                        raise RuntimeError('A distraction changed the policy before the first intervention')
                elif 'distractor' in predictions:
                    control = {**real, 'reused_no_search': True}
                if 'distractor' in predictions:
                    predictions['distractor'].append(control)
                if cfg.get('prompt_comparison'):
                    concise = episode(model, tok, row, initial, retrieve, data['corpus'], cfg, 'concise')
                    predictions['concise'].append(concise)
                    control = (episode(model, tok, row, initial, retrieve, data['corpus'], cfg, 'concise_distractor')
                               if concise['trajectory']['queries'] else {**concise, 'reused_no_search': True})
                    first = concise['trajectory']['turns'][0]['end']
                    control_first = control['trajectory']['turns'][0]['end']
                    if concise['trajectory']['input_ids'][:first] != control['trajectory']['input_ids'][:control_first]:
                        raise RuntimeError('A distraction changed concise actions before the intervention')
                    predictions['concise_distractor'].append(control)
                else:
                    predictions['reader_fixed'].append(episode(model, tok, row, initial, retrieve, data['corpus'], cfg, 'reader_fixed'))
                    gold, reason = oracle_case(tok, row, cfg)
                    oracle_eligibility.append({'id': row['id'], 'eligible': gold is not None, 'reason': reason})
                    if gold is not None:
                        predictions['reader_gold'].append(episode(model, tok, row, gold, retrieve, data['corpus'], cfg, 'reader_gold'))
                if not minimal:
                    probes.append({'id': row['id'], 'split': 'dev',
                        'support_annotation_valid': oracle_pack(row) is not None,
                        'initial_support_visible': support_visible(row, initial, [], tok),
                        **tag_probe(model, tok, row['question'], initial)})
                if (i + 1) % 16 == 0 or i + 1 == len(data['dev']):
                    print(json.dumps({'stage': 'prompt_comparison' if cfg.get('prompt_comparison') else 'reader_comparison' if cfg.get('reader_comparison') else 'tool_diagnosis', 'adapter': spec['name'],
                        'evaluated': i + 1, 'total': len(data['dev']), 'seconds': time.monotonic() - started}), flush=True)
                    for kind, rows in predictions.items():
                        write_json(arm / (kind + '.json'), rows)
                    if not minimal:
                        write_json(arm / 'tag_probes.json', probes)
                    if not cfg.get('prompt_comparison'):
                        write_json(arm / 'oracle_eligibility.json', oracle_eligibility)
                    else:
                        write_json(destination / 'frozen_query_cache.json', cache)
            training_probe = [] if minimal else sorted(data['train'],
                key=lambda r: fingerprint([cfg['seed'], r['id']]))[:cfg['train_probe_rows']]
            for row in training_probe:
                initial = packs[row['id']]
                probes.append({'id': row['id'], 'split': 'train',
                    'support_annotation_valid': oracle_pack(row) is not None,
                    'initial_support_visible': support_visible(row, initial, [], tok),
                    **tag_probe(model, tok, row['question'], initial)})
            if not minimal:
                write_json(arm / 'tag_probes.json', probes)
            if state_hash(adapter_state(model)) != before or any(p.grad is not None for p in model.parameters()):
                raise RuntimeError('A frozen diagnostic changed adapter weights')
            results[spec['name']] = {'unchanged_adapter_hash': before,
                'counts': {kind: len(rows) for kind, rows in predictions.items()},
                'correct': {kind: sum(r['em'] for r in rows) for kind, rows in predictions.items()},
                'parent_replay_exact': True, 'training_updates': 0}
            write_json(arm / 'result.json', results[spec['name']])
    if cfg.get('prompt_comparison'):
        write_json(destination / 'frozen_query_cache.json', cache)
    write_json(destination / 'completed.json', {'checkpoints': list(results), 'training_updates': 0,
        'seconds': time.monotonic() - started, 'data_hash': data['data_hash'], 'performance_claim': False})
    return results


def audit_episode(tok, row, truth, initial, cfg, kind='natural'):
    """Rebuild prompt, sampled actions, conditioning masks and raw outcome scores."""
    from posttrain.rl.search_format import parse_model_turn

    ep = row['trajectory']
    prefix = tok.encode(_render_prompt(tok, tok, search_prompt(truth['question'], initial,
        search=not kind.startswith('reader_'), concise_answer=kind.startswith('concise'))), add_special_tokens=False)
    if ep['input_ids'][:ep['turns'][0]['start']] != prefix:
        raise ValueError('Intervention changed the initial prompt')
    if kind.startswith('reader_') and (ep['queries'] or ep['retrieved_titles'] or row['observations']):
        raise ValueError('A reader-only arm executed a tool')
    mask = [0] * len(ep['input_ids'])
    cursor, observation_index = len(prefix), 0
    if len(ep['turns']) > (1 if kind.startswith('reader_') else cfg['max_searches'] + 1):
        raise ValueError('Too many diagnostic actions')
    for turn in ep['turns']:
        if (turn['start'] != cursor or not 0 < turn['start'] < turn['end'] <= len(mask)
                or turn['end'] - turn['start'] > cfg['max_new_tokens']):
            raise ValueError('Invalid diagnostic action span')
        mask[turn['start']:turn['end']] = [1] * (turn['end'] - turn['start'])
        if tok.decode(ep['input_ids'][turn['start']:turn['end']], skip_special_tokens=True) != turn['text']:
            raise ValueError('Decoded action differs from its sampled tokens')
        parsed_turn = parse_model_turn(turn['text'])
        if parsed_turn['kind'] != turn['kind']:
            raise ValueError('Diagnostic action kind differs')
        cursor = turn['end']
        if parsed_turn['kind'] == 'search' and observation_index < len(row['observations']):
            obs = row['observations'][observation_index]
            if parsed_turn['query'] != obs['query']:
                raise ValueError('Diagnostic query differs from its action')
            cursor += len(obs['used_ids'])
            observation_index += 1
    if (cursor != len(mask) or observation_index != len(row['observations'])
            or ep['queries'] != [o['query'] for o in row['observations']]
            or ep['retrieved_titles'] != [t for o in row['observations'] for t in o['used_titles']]):
        raise ValueError('Diagnostic observation history differs')
    if mask != ep['action_mask'] or len(mask) > cfg['max_context']:
        raise ValueError('Diagnostic action mask or budget differs')
    if cfg.get('prompt_comparison') or cfg.get('experiment') == 'evidence-selection':
        last = ep['turns'][-1]
        if last['stop_reason'] == 'length':
            expected_stop = 'completion_limit'
            if last['end'] - last['start'] != min(cfg['max_new_tokens'], cfg['max_context'] - last['start']):
                raise ValueError('Completion limit does not match its action budget')
        elif last['kind'] in ['answer', 'malformed']:
            expected_stop = last['kind']
        else:
            expected_stop = 'search_limit' if len(ep['queries']) == cfg['max_searches'] else 'context_limit'
        if ep['stop_reason'] != expected_stop or ep['malformed'] != (expected_stop == 'malformed'):
            raise ValueError('Recorded diagnostic stop reason differs from raw actions')
    if ep['stop_reason'] == 'answer':
        parsed = parse_model_turn(ep['turns'][-1]['text'])
        if parsed['kind'] != 'answer' or parsed['answer'] != ep['final_answer']:
            raise ValueError('Raw answer parse differs')
    elif ep['final_answer']:
        raise ValueError('An unfinished diagnostic received an answer')
    if row['gold'] != truth['answer'] or row['prediction'] != ep['final_answer']:
        raise ValueError('Diagnostic answer labels or predictions differ')
    if row['em'] != exact_match(row['prediction'], truth['answer']) or abs(row['f1'] - token_f1(row['prediction'], truth['answer'])) > 1e-8:
        raise ValueError('Diagnostic answer scores differ')
    return prefix


def review(directory, *, expected_source_hash=None):
    """Recompute paired results and verify every evidence intervention offline."""
    import math
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from posttrain.rl.search_format import parse_model_turn

    root = Path(directory)
    if (root / 'hotpot-results').exists():
        root = root / 'hotpot-results'
    manifest = json.loads((root / 'manifest.json').read_text())
    cfg = manifest['config']
    if expected_source_hash and cfg['source_hash'] != expected_source_hash:
        raise ValueError('Diagnostic source differs from the accepted submission')
    data = json.loads((root / 'data.json').read_text())
    if fingerprint(data['train'] + data['dev']) != data['data_hash']:
        raise ValueError('Diagnostic data hash differs')
    parent = data['diagnostic_parent']
    by_id = {r['id']: r for r in data['train'] + data['dev']}
    minimal = cfg.get('reader_comparison') or cfg.get('prompt_comparison')
    if manifest['training_updates'] != 0 or list(root.rglob('training_state.pt')) or list(root.rglob('updates.jsonl')):
        raise ValueError('A frozen diagnostic contains optimizer updates or artifacts')
    dev_ids = [r['id'] for r in data['dev']]
    if set(by_id) & (set(data['excluded_ids']) | set(data['reserved_audit_ids'])):
        raise ValueError('Reserved data entered diagnosis')
    tok = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    plan = None
    if cfg.get('reader_comparison'):
        expected_plan = reader_plan(tok, data, cfg)
        if json.loads((root / 'reader_plan.json').read_text()) != expected_plan:
            raise ValueError('Shared reader prompt plan differs')
        plan = {p['id']: p for p in expected_plan}
    if cfg.get('prompt_comparison'):
        expected_plan = prompt_plan(tok, data, cfg)
        if json.loads((root / 'prompt_plan.json').read_text()) != expected_plan:
            raise ValueError('Production prompt plan differs')
        plan = {p['id']: p for p in expected_plan}
    docs = {p['title']: p for p in data['corpus']}
    retrieval_cache = {}
    if cfg.get('prompt_comparison'):
        from posttrain.retrieve.bm25 import Bm25Index
        retrieval_cache = json.loads((root / 'frozen_query_cache.json').read_text())
        _, inherited = frozen_retrieval(parent, data['corpus'], tok, cfg, lambda q: None)
        if any(retrieval_cache.get(q) != titles for q, titles in inherited.items()):
            raise ValueError('Inherited retrieval tie choices changed')
        index = Bm25Index(data['corpus'])
        # Full scores allow inherited tie choices, while rejecting lower-scoring documents.
        for query, titles in retrieval_cache.items():
            ranked = index.search(query, len(docs))
            scores = dict(ranked)
            selected = [scores.get(t, -math.inf) for t in titles]
            if (len(set(titles)) != cfg['k'] or len(titles) != cfg['k']
                    or sorted(selected, reverse=True) != [s for _, s in ranked[:cfg['k']]]
                    or selected != sorted(selected, reverse=True)):
                raise ValueError('Cached query results differ from frozen BM25 scores')
    results, reader_outputs = {}, {}
    for spec in parent['adapters']:
        arm = root / spec['name']
        weights = arm / 'adapter_model.safetensors'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != spec['weights']['sha256']:
            raise ValueError('A diagnostic changed the frozen checkpoint')
        raw = load_file(weights)
        named = {k.replace('.lora_A.', '.lora_A.default.').replace('.lora_B.', '.lora_B.default.'): v for k, v in raw.items()}
        reported = json.loads((arm / 'result.json').read_text())
        if state_hash(named) != spec['state_hash'] or reported['unchanged_adapter_hash'] != spec['state_hash']:
            raise ValueError('Diagnostic starting or final weights differ')
        stages = {}
        reference = {r['id']: r for r in parent['evaluations'][spec['name']]}
        for kind in prediction_kinds(cfg):
            rows = json.loads((arm / (kind + '.json')).read_text())
            expected_ids = dev_ids
            if kind == 'reader_gold':
                expected_ids = [r['id'] for r in data['dev'] if oracle_case(tok, r, cfg)[0] is not None]
            if [r['id'] for r in rows] != expected_ids:
                raise ValueError('Diagnostic IDs or oracle eligibility changed')
            for row in rows:
                truth = by_id[row['id']]
                ep = row['trajectory']
                initial = oracle_pack(truth) if kind == 'reader_gold' else parent['evidence_packs'][row['id']]
                prefix = audit_episode(tok, row, truth, initial, cfg, kind)
                if plan is not None and kind.startswith('reader_') and prefix != plan[row['id']]['prompts'][kind]['input_ids']:
                    raise ValueError('Checkpoints did not receive identical reader inputs')
                if cfg.get('prompt_comparison') and prefix != plan[row['id']]['prompts']['concise' if kind.startswith('concise') else 'natural']:
                    raise ValueError('Checkpoints did not receive identical production inputs')
                for i, obs in enumerate(row['observations']):
                    if cfg.get('prompt_comparison') and obs['real_titles'] != retrieval_cache.get(obs['query']):
                        raise ValueError('Observation differs from frozen retrieval cache')
                    real = crop_passages(tok, [docs[title] for title in obs['real_titles']], cfg['passage_tokens'])
                    if observation_ids(tok, real, cfg['max_observation_tokens']) != obs['real_ids']:
                        raise ValueError('Recorded real observation differs from corpus text')
                    used = real
                    if kind.endswith('distractor'):
                        used = crop_passages(tok, distractors(data['corpus'], row['id'], obs['query'],
                            {p['title'] for p in real + initial}, cfg['k']), cfg['passage_tokens'])
                    expected = matched_observation(tok, used, obs['real_ids']) if kind.endswith('distractor') else obs['real_ids']
                    if [p['title'] for p in used] != obs['used_titles'] or obs['used_ids'] != expected:
                        raise ValueError('Evidence intervention differs from its frozen rule')
                    if len(obs['used_ids']) != len(obs['real_ids']):
                        raise ValueError('Evidence control changed token length')
                    start = ep['turns'][i]['end']
                    if ep['input_ids'][start:start + len(expected)] != expected:
                        raise ValueError('The rollout did not see the recorded intervention')
                if row['all_support_visible'] != support_visible(truth, initial, row['observations'], tok):
                    raise ValueError('Visible supporting-fact diagnostic differs')
                if row['support_annotation_valid'] != (oracle_pack(truth) is not None):
                    raise ValueError('Support annotation validity differs')
                if kind == 'natural' and ep['input_ids'] != reference[row['id']]['trajectory']['input_ids']:
                    raise ValueError('Parent checkpoint did not replay exactly')
            stages[kind] = rows
            if reported['counts'][kind] != len(rows) or reported['correct'][kind] != sum(r['em'] for r in rows):
                raise ValueError('Reported diagnostic counts differ')
        for real_kind, control_kind in [('natural', 'distractor'), ('concise', 'concise_distractor')]:
            for real, control in zip(stages.get(real_kind, []), stages.get(control_kind, [])):
                a, b = real['trajectory'], control['trajectory']
                if not a['queries']:
                    if a != b:
                        raise ValueError('A no-search control changed the rollout')
                elif a['input_ids'][:a['turns'][0]['end']] != b['input_ids'][:b['turns'][0]['end']]:
                    raise ValueError('The control changed tokens before its first intervention')
        if reported['training_updates'] != 0 or not reported['parent_replay_exact']:
            raise ValueError('Frozen diagnostic checkpoint record differs')
        if cfg.get('prompt_comparison'):
            results[spec['name']] = prompt_outcomes(stages, data, tok)
            results[spec['name']].update(parent_replay_exact=True, unchanged_adapter_hash=spec['state_hash'])
            continue
        probes = [] if minimal else json.loads((arm / 'tag_probes.json').read_text())
        train_ids = [r['id'] for r in sorted(data['train'], key=lambda r: fingerprint([cfg['seed'], r['id']]))[:cfg['train_probe_rows']]]
        expected_probes = [] if minimal else [('dev', id) for id in dev_ids] + [('train', id) for id in train_ids]
        if [(p['split'], p['id']) for p in probes] != expected_probes:
            raise ValueError('Tag-probe split changed')
        for p in probes:
            truth = by_id[p['id']]
            if p['support_annotation_valid'] != (oracle_pack(truth) is not None):
                raise ValueError('Tag-probe annotation validity differs')
            if p['initial_support_visible'] != support_visible(truth, parent['evidence_packs'][p['id']], [], tok):
                raise ValueError('Tag-probe initial support classification differs')
            for name in ['search', 'answer']:
                values = p[name]
                if values['token_ids'] != tok.encode('<' + name + '>', add_special_tokens=False) or len(values['logprobs']) != len(values['token_ids']):
                    raise ValueError('Tag-probe token probabilities are misaligned')
                if not all(math.isfinite(v) and v <= 0 for v in values['logprobs']) or abs(sum(values['logprobs']) - values['logp']) > 1e-7:
                    raise ValueError('Tag-probe sequence probability differs')
            if abs(p['log_odds_search_over_answer'] - (p['search']['logp'] - p['answer']['logp'])) > 1e-7:
                raise ValueError('Tag-probe log odds differ')
        def delta(left, right):
            return paired_bootstrap_delta([r['em'] for r in left], [r['em'] for r in right])
        searched = [i for i, r in enumerate(stages['natural']) if r['trajectory']['queries']]
        oracle_ids = {r['id'] for r in stages['reader_gold']}
        eligible_fixed = [r for r in stages['reader_fixed'] if r['id'] in oracle_ids]
        tag_summary = {}
        for split in ['train', 'dev']:
            for visible in [True, False]:
                values = [p['log_odds_search_over_answer'] for p in probes if p['split'] == split
                    and p['support_annotation_valid'] and p['initial_support_visible'] == visible]
                tag_summary[f'{split}_support_visible_{visible}'] = {'n': len(values),
                    'mean_tag_log_odds': sum(values) / len(values) if values else None,
                    'search_tag_preferred': sum(v > 0 for v in values)}
        eligibility = [{'id': r['id'], 'eligible': oracle_case(tok, r, cfg)[0] is not None,
                        'reason': oracle_case(tok, r, cfg)[1]} for r in data['dev']]
        if json.loads((arm / 'oracle_eligibility.json').read_text()) != eligibility:
            raise ValueError('Oracle eligibility reasons differ')
        results[spec['name']] = {'oracle_eligibility': dict(Counter(r['reason'] for r in eligibility)),
            'evaluations': {kind: {'n': len(rows), 'correct': sum(r['em'] for r in rows),
            'searched': sum(bool(r['trajectory']['queries']) for r in rows),
            'stop_reasons': dict(Counter(r['trajectory']['stop_reason'] for r in rows)),
            'support_visible': sum(r['all_support_visible'] for r in rows)} for kind, rows in stages.items()},
            'real_minus_distractor': delta(stages['distractor'], stages['natural']) if 'distractor' in stages else None,
            'real_minus_distractor_searched_subset': delta([stages['distractor'][i] for i in searched],
                [stages['natural'][i] for i in searched]) if searched and 'distractor' in stages else None,
            'oracle_reader_minus_fixed_reader': delta(eligible_fixed, stages['reader_gold']) if oracle_ids else None,
            'tag_probes': tag_summary, 'parent_replay_exact': True, 'unchanged_adapter_hash': spec['state_hash']}
        if cfg.get('reader_comparison'):
            if reported['training_updates'] != 0 or not reported['parent_replay_exact']:
                raise ValueError('Frozen reader checkpoint record differs')
            reader_outputs[spec['name']] = {k: stages[k] for k in ['reader_fixed', 'reader_gold']}
            old = data.get('reader_replay_reference', {}).get(spec['name'], {})
            for kind, reference_rows in old.items():
                if [r['trajectory']['input_ids'] for r in stages[kind]] != [r['trajectory']['input_ids'] for r in reference_rows]:
                    raise ValueError('Historical reader reference did not replay exactly')
            results[spec['name']]['historical_reader_replay_exact'] = bool(old)
    completed = json.loads((root / 'completed.json').read_text())
    if completed['training_updates'] != 0 or set(completed['checkpoints']) != set(results):
        raise ValueError('Diagnostic completion marker differs')
    comparisons = reader_comparisons(reader_outputs, data, tok, cfg) if reader_outputs else {}
    return {'source_hash': cfg['source_hash'], 'parent_source_hash': parent['source_hash'], 'data_hash': data['data_hash'],
        'checkpoints': results, 'training_updates': 0, 'performance_claim': False, 'final_test_loaded': False,
        'reader_comparisons': comparisons, 'shared_reader_inputs_verified': bool(cfg.get('reader_comparison')) and plan is not None,
        'shared_production_inputs_verified': bool(cfg.get('prompt_comparison')) and plan is not None,
        'tag_probe_interpretation': 'Not run' if minimal else 'Relative likelihood of two candidate opening tags, not a calibrated probability of searching',
        'oracle_interpretation': 'Not run' if cfg.get('prompt_comparison') else 'Labeled supporting sentences replace evidence for an eligible paired reader-only diagnostic'}


def paired_contrast(left, right):
    if [r['id'] for r in left] != [r['id'] for r in right]:
        raise ValueError('Prompt contrast IDs differ')
    return {**paired_bootstrap_delta([r['em'] for r in left], [r['em'] for r in right]),
        'gained_ids': [b['id'] for a, b in zip(left, right) if b['em'] > a['em']],
        'lost_ids': [b['id'] for a, b in zip(left, right) if b['em'] < a['em']]}



def policy_summary(rows, controls, data, tok, packs):
    """Summarize scored tool trajectories and literal support under their own packs."""
    from statistics import median
    truth = {r['id']: r for r in data['dev']}
    contrast = paired_contrast
    searched = [i for i, r in enumerate(rows) if r['trajectory']['queries']]
    coverage, queries = [], []
    for r in rows:
        row, initial = truth[r['id']], packs[r['id']]
        facts = oracle_pack(row)
        if facts is None:
            continue
        sentences = {p['title']: p['sentences'] for p in row['paragraphs']}
        supports = [normalize_answer(sentences[f['title']][f['sent_id']]) for f in row['supporting_facts']]
        def visible(obs):
            text = normalize_answer(observation(initial) + '\n'.join(tok.decode(o['used_ids'], skip_special_tokens=True) for o in obs))
            return {i for i, sentence in enumerate(supports) if sentence and sentence in text}
        before = visible([])
        after = visible(r['observations'])
        coverage.append({'id': r['id'], 'initial_facts': len(before), 'final_facts': len(after),
            'total_facts': len(supports), 'added_facts': len(after - before),
            'initial_complete': len(before) == len(supports), 'final_complete': len(after) == len(supports),
            'correct': r['em']})
        for i, obs in enumerate(r['observations']):
            queries.append({'id': r['id'], 'query_index': i + 1, 'query': obs['query'],
                'added_facts': len(visible(r['observations'][:i+1]) - visible(r['observations'][:i])),
                'real_titles': obs['real_titles']})
    initially_complete = {c['id'] for c in coverage if c['initial_complete']}
    initially_incomplete = {c['id'] for c in coverage if not c['initial_complete']}
    added_support = {c['id'] for c in coverage if c['added_facts'] > 0}
    return {
        'n': len(rows), 'correct': sum(r['em'] for r in rows), 'searched_questions': len(searched),
        'search_calls': sum(len(r['trajectory']['queries']) for r in rows),
        'second_search_questions': sum(len(r['trajectory']['queries']) > 1 for r in rows),
        'stop_reasons': dict(Counter(r['trajectory']['stop_reason'] for r in rows)),
        'median_prediction_words': median(len(r['prediction'].split()) for r in rows),
        'real_minus_distractor': contrast(controls, rows),
        'real_minus_distractor_searched': contrast([controls[i] for i in searched], [rows[i] for i in searched]) if searched else None,
        'coverage_eligible': len(coverage), 'invalid_support_annotations': len(rows) - len(coverage),
        'questions_adding_support': sum(r['added_facts'] > 0 for r in coverage),
        'questions_completing_support': sum(not r['initial_complete'] and r['final_complete'] for r in coverage),
        'correct_with_added_support': sum(r['correct'] for r in coverage if r['added_facts'] > 0),
        'initial_complete_correct': sum(r['em'] for r in rows if r['id'] in initially_complete),
        'initial_complete_n': len(initially_complete),
        'initial_incomplete_correct': sum(r['em'] for r in rows if r['id'] in initially_incomplete),
        'initial_incomplete_n': len(initially_incomplete),
        'added_support_and_real_better_ids': [r['id'] for r, c in zip(rows, controls)
            if r['em'] > c['em'] and r['id'] in added_support],
        'coverage': coverage, 'query_fact_gains': queries}


def prompt_outcomes(stages, data, tok):
    """Keep exact-match accuracy, search behavior and evidence effects separate."""
    packs = data['diagnostic_parent']['evidence_packs']

    contrast = paired_contrast

    no_search_both = [i for i, (a, b) in enumerate(zip(stages['natural'], stages['concise']))
                      if not a['trajectory']['queries'] and not b['trajectory']['queries']]
    result = {'concise_minus_production': contrast(stages['natural'], stages['concise']),
        'no_search_in_either_prompt': contrast([stages['natural'][i] for i in no_search_both],
            [stages['concise'][i] for i in no_search_both]) if no_search_both else None,
        'search_use_delta': paired_bootstrap_delta(
            [int(bool(r['trajectory']['queries'])) for r in stages['natural']],
            [int(bool(r['trajectory']['queries'])) for r in stages['concise']]), 'conditions': {}}
    for kind, control_kind in [('natural', 'distractor'), ('concise', 'concise_distractor')]:
        result['conditions'][kind] = policy_summary(stages[kind], stages[control_kind], data, tok, packs)
    result['interpretation'] = ('EM is unchanged. Literal supporting-fact gains are evidence proxies, not accuracy gains. '
        'Matched-length real-versus-distractor effects measure whole interactive trajectories after the first intervention. '
        'Search subsets differ between prompts. Paired intervals on reused development data are descriptive.')
    return result


def reader_comparisons(outputs, data, tok, cfg):
    """Paired retention and evidence contrasts on identical questions and prompts."""
    def contrast(left, right):
        if [r['id'] for r in left] != [r['id'] for r in right]:
            raise ValueError('Reader contrast IDs differ')
        return {**paired_bootstrap_delta([r['em'] for r in left], [r['em'] for r in right]),
            'gained_ids': [b['id'] for a, b in zip(left, right) if b['em'] > a['em']],
            'lost_ids': [b['id'] for a, b in zip(left, right) if b['em'] < a['em']]}
    conditions = {r['id']: support_visible(r, data['diagnostic_parent']['evidence_packs'][r['id']], [], tok)
                  for r in data['dev'] if oracle_pack(r) is not None}
    summary = {'between_checkpoints': {}, 'within_checkpoints': {},
        'interpretation': 'Identical reader inputs isolate checkpoint differences for this prompt. Oracle evidence is labeled diagnosis, not deployment performance. Adaptive development intervals are descriptive.'}
    for name, stages in outputs.items():
        eligible = {r['id'] for r in stages['reader_gold']}
        summary['within_checkpoints'][name] = {
            'gold_minus_fixed': contrast([r for r in stages['reader_fixed'] if r['id'] in eligible], stages['reader_gold'])}
        for visible in [False, True]:
            summary['within_checkpoints'][name]['initial_support_complete_' + str(visible)] = {
                kind: {'n': len(chosen := [r for r in rows if r['id'] in conditions and conditions[r['id']] == visible]),
                       'correct': sum(r['em'] for r in chosen)} for kind, rows in stages.items()}
        for reference in cfg['reader_references']:
            if reference not in outputs:
                raise ValueError('Missing reader comparison reference checkpoint')
            if reference == name:
                continue
            summary['between_checkpoints'][name + '_minus_' + reference] = {
                kind: contrast(outputs[reference][kind], rows) for kind, rows in stages.items()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--expected-source-hash')
    args = parser.parse_args()
    print(json.dumps(review(args.directory, expected_source_hash=args.expected_source_hash), indent=2))


if __name__ == '__main__':
    main()

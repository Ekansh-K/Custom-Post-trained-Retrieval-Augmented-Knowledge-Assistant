"""Training-only grounded demonstrations and a paired SFT ablation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from posttrain.eval.metrics import exact_match, normalize_answer, paired_bootstrap_delta, token_f1
from posttrain.generate.run import _render_prompt
from posttrain.rl.diagnose import checked_input, episode, frozen_retrieval, oracle_pack
from posttrain.rl.repair import adapter_state, fingerprint, frozen_weights, load_model, state_hash, write_json
from posttrain.rl.trajectory import Trajectory, action_logprobs, observation, observation_ids, search_prompt


def literal(query, text):
    query, text = query.casefold(), text.casefold()
    if not query:
        return False
    start = text.find(query)
    while start >= 0:
        end = start + len(query)
        word = lambda c: c.isalnum() or c == '_'
        if (start == 0 or not word(text[start - 1])) and (end == len(text) or not word(text[end])):
            return True
        start = text.find(query, start + 1)
    return False


def visible_facts(row, text):
    paragraphs = {p['title']: p for p in row['paragraphs']}
    visible = normalize_answer(text)
    return {i for i, f in enumerate(row['supporting_facts'])
            if normalize_answer(paragraphs[f['title']]['sentences'][f['sent_id']]) in visible}


def best_grounded_query(tok, row, visible, facts, retrieve, corpus, cfg, excluded):
    """Rank literally available queries using training supporting-fact gains."""
    candidates = sorted({p['title'] for p in corpus if literal(p['title'], visible)
        and p['title'] not in excluded and normalize_answer(p['title']) != normalize_answer(row['answer'])})
    options = []
    for query in candidates:
        more = retrieve(query)
        ids = observation_ids(tok, more, cfg['max_observation_tokens'])
        text = tok.decode(ids, skip_special_tokens=True)
        gained = visible_facts(row, text) - facts
        if gained:
            options.append((-len(gained), query, more, ids, text, gained))
    return min(options, key=lambda x: (x[0], x[1])) if options else None


def grounded_trace(tok, row, initial, retrieve, corpus, cfg):
    """Select visible-title queries by actual training-fact gains, then verify all facts.

    Training labels rank available queries. They never supply query candidates.
    This strict literal rule intentionally excludes some inferable queries.
    """
    if oracle_pack(row) is None:
        return None, 'invalid_support_annotation'
    prefix = tok.encode(_render_prompt(tok, tok, search_prompt(row['question'], initial)), add_special_tokens=False)
    trace = Trajectory(list(prefix), [0] * len(prefix))
    evidence = observation(initial)
    visible = row['question'] + '\n' + evidence
    facts = visible_facts(row, evidence)
    ledger = []
    for _ in range(cfg['max_searches']):
        if len(facts) == len(row['supporting_facts']):
            break
        chosen = best_grounded_query(tok, row, visible, facts, retrieve, corpus, cfg, trace.queries)
        if chosen is None:
            return None, 'no_visible_query_with_fact_gain'
        _, query, more, ids, text, gained = chosen
        action = '<search>' + query + '</search>'
        start = len(trace.input_ids)
        trace.append(tok.encode(action, add_special_tokens=False), action=True)
        trace.turns.append({'start': start, 'end': len(trace.input_ids), 'text': action,
                            'kind': 'search', 'stop_reason': 'supervised'})
        trace.queries.append(query)
        trace.retrieved_titles.extend(p['title'] for p in more)
        trace.append(ids, action=False)
        ledger.append({'query': query, 'new_fact_indices': sorted(gained),
                       'titles': [p['title'] for p in more], 'observation_ids': ids})
        visible += '\n' + text
        evidence += '\n' + text
        facts = visible_facts(row, evidence)
    if len(facts) != len(row['supporting_facts']):
        return None, 'incomplete_support'
    action = '<answer>' + row['answer'] + '</answer>'
    ids = tok.encode(action, add_special_tokens=False)
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id)
    start = len(trace.input_ids)
    trace.append(ids, action=True)
    trace.turns.append({'start': start, 'end': len(trace.input_ids), 'text': action,
                        'kind': 'answer', 'stop_reason': 'supervised'})
    trace.final_answer, trace.stop_reason = row['answer'], 'supervised'
    if len(trace.input_ids) > cfg['max_context']:
        return None, 'context_budget'
    if any(t['end'] - t['start'] > cfg['max_new_tokens'] for t in trace.turns):
        return None, 'action_budget'
    return {'trajectory': trace.to_dict(), 'evidence_gains': ledger}, 'eligible'


def curate(tok, rows, original, packs, retrieve, corpus, cfg):
    """This function accepts training rows only; the caller checks the split."""
    teachers = {r['id']: r['trajectory'] for r in original}
    if set(teachers) - {r['id'] for r in rows}:
        raise ValueError('Original demonstrations must be training-only')
    pairs, audit = [], []
    for row in rows:
        if row['id'] not in teachers:
            audit.append({'id': row['id'], 'reason': 'no_original_verified_trace'})
            continue
        built, reason = grounded_trace(tok, row, packs[row['id']], retrieve, corpus, cfg)
        audit.append({'id': row['id'], 'reason': reason})
        if built:
            old = teachers[row['id']]
            pairs.append({'id': row['id'], 'original': old, 'grounded': built['trajectory'],
                'evidence_gains': built['evidence_gains'],
                'changed': old['input_ids'] != built['trajectory']['input_ids']})
    return {'pairs': pairs, 'audit': audit,
        'summary': {'reasons': dict(Counter(r['reason'] for r in audit)), 'paired_questions': len(pairs),
            'changed_questions': sum(p['changed'] for p in pairs),
            'original_search_questions': sum(bool(p['original']['queries']) for p in pairs),
            'grounded_search_questions': sum(bool(p['grounded']['queries']) for p in pairs)}}


def verify_study(data, cfg, tok):
    """Rebuild both teaching paths from training rows and frozen corpus passages."""
    from posttrain.rl.diagnose import crop_passages
    from posttrain.rl.trajectory import supervised_search_trace
    study = data['grounded_ablation']
    docs = {p['title']: p for p in data['corpus']}
    def retrieve(query):
        values = study['training_query_cache'][query]
        if values != crop_passages(tok, [docs[p['title']] for p in values], cfg['passage_tokens']):
            raise ValueError('Training retrieval differs from frozen corpus passages')
        return values
    rows = {r['id']: r for r in data['train']}
    packs = data['diagnostic_parent']['evidence_packs']
    for item in study['original_demonstrations']:
        if item['id'] not in rows:
            raise ValueError('Original demonstration is outside training data')
        trace = supervised_search_trace(tok, rows[item['id']], packs[item['id']], retrieve, cfg)
        if trace is None or trace.to_dict() != item['trajectory']:
            raise ValueError('Original supervised trace does not reproduce')
    expected = curate(tok, data['train'], study['original_demonstrations'], packs, retrieve, data['corpus'], cfg)
    if any(expected[k] != study[k] for k in ['pairs', 'audit', 'summary']):
        raise ValueError('Grounded curation does not reproduce')
    return expected['summary']


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def arm_specs(cfg):
    if cfg.get('fresh_corrections'):
        return {name: (name, None) for name in ['ordinary', 'answer_repair', 'search_continuation']}
    if 'first_decision_mass' in cfg:
        mass = cfg['first_decision_mass']
        if not 0 < mass < 1:
            raise ValueError('First decision mass must be between zero and one')
        return {'token_mean': ('grounded', None), 'decision': ('grounded', mass)}
    return {'original': ('original', None), 'grounded': ('grounded', None)}


def decision_index(tok, trace):
    """Locate the first distinguishing tag token among all supervised actions."""
    tags = [tok.encode('<' + kind + '>', add_special_tokens=False) for kind in ['search', 'answer']]
    differing = next((i for i, (a, b) in enumerate(zip(*tags)) if a != b), None)
    if differing is None:
        raise ValueError('Opening tags have no distinguishing token')
    first = trace.turns[0]
    kind = first['kind']
    if kind not in ['search', 'answer']:
        raise ValueError('Initial supervised action is not a canonical tag')
    tag = tags[['search', 'answer'].index(kind)]
    start = first['start']
    # BPE may merge the closing '>' with the first query/answer character.
    # Only the common prefix and the distinguishing token must match here.
    if trace.input_ids[start:start + differing + 1] != tag[:differing + 1] or not trace.action_mask[start + differing]:
        raise ValueError('Initial supervised tag tokenization differs')
    return sum(trace.action_mask[:start + differing])


def loss_weights(tok, trace, mass=None):
    count = sum(trace.action_mask)
    index = decision_index(tok, trace)
    if count < 2:
        raise ValueError('Decision supervision requires remaining action tokens')
    weights = [1 / count] * count if mass is None else [(1 - mass) / (count - 1)] * count
    if mass is not None:
        weights[index] = mass
    return index, weights


def supervised_loss(logprobs, index, weights):
    """A normalized action-token objective and independently checkable components."""
    if logprobs.ndim != 1 or len(logprobs) != len(weights):
        raise ValueError('Supervised probabilities differ from loss weights')
    decision = -logprobs[index]
    remaining = -(logprobs.sum() - logprobs[index]) / (len(logprobs) - 1)
    loss = -(logprobs * logprobs.new_tensor(weights)).sum()
    return loss, decision, remaining


def run(cfg, output, excluded_ids, *, prepared_data=None, input_root='/kaggle/input'):
    import torch
    from posttrain.rl.repair import make_environment

    data = prepared_data
    if data is None or fingerprint(data['train'] + data['dev']) != data['data_hash']:
        raise ValueError('Frozen training/development data required')
    train_ids = {r['id'] for r in data['train']}
    dev_ids = {r['id'] for r in data['dev']}
    if train_ids & dev_ids or (train_ids | dev_ids) & (set(excluded_ids) | set(data['reserved_audit_ids']) | set(data['excluded_ids'])):
        raise ValueError('Reserved or overlapping questions entered the ablation')
    study = data['grounded_ablation']
    if not study['pairs'] or not any(p['changed'] for p in study['pairs']) or {p['id'] for p in study['pairs']} - train_ids:
        raise ValueError('No changed, training-only paired demonstrations')
    parent = data['diagnostic_parent']
    for key in ['model_id', 'model_revision', 'lora_r', 'max_context', 'max_new_tokens',
                'max_prompt_tokens', 'max_observation_tokens', 'max_searches', 'passage_tokens', 'k']:
        if cfg[key] != parent['config'][key]:
            raise ValueError('Setting differs from the parent: ' + key)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'manifest.json').exists():
        raise FileExistsError('Refusing to overwrite an existing ablation')
    write_json(dest / 'manifest.json', {'config': cfg, 'data_hash': data['data_hash'],
        'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
        'final_test_loaded': False, 'equal_updates_and_question_order': True, 'compute_matched': False})
    write_json(dest / 'data.json', data)
    starting_name = cfg.get('starting_adapter_name', 'sft128')
    spec = next(s for s in parent['adapters'] if s['name'] == starting_name)
    weight = checked_input(Path(input_root), spec['weights'])
    acfg = checked_input(Path(input_root), spec['adapter_config'])
    architecture = json.loads(acfg.read_text())
    if (architecture['r'] != cfg['lora_r'] or architecture['lora_alpha'] != 2 * cfg['lora_r']
            or architecture['base_model_name_or_path'] != cfg['model_id']
            or sorted(architecture['target_modules']) != sorted(cfg.get('lora_targets', ['q_proj', 'k_proj', 'v_proj', 'o_proj']))):
        raise ValueError('Starting adapter architecture differs from the pinned base')
    start_dir = dest / 'starting_adapter'
    start_dir.mkdir()
    import shutil
    shutil.copyfile(weight, start_dir / 'adapter_model.safetensors')
    shutil.copyfile(acfg, start_dir / 'adapter_config.json')
    seed_all(cfg['seed'])
    model, tok = load_model({**cfg, 'adapter': str(start_dir)})
    verify_study(data, cfg, tok)
    tok.save_pretrained(dest / 'tokenizer')
    start = adapter_state(model)
    if state_hash(start) != spec['state_hash']:
        raise ValueError('Starting adapter differs')
    fallback, _ = make_environment(data, cfg, tok)
    retrieve, _ = frozen_retrieval(parent, data['corpus'], tok, cfg, fallback)
    packs = parent['evidence_packs']
    started = time.monotonic()

    def budget():
        if time.monotonic() - started > cfg['max_ablation_seconds']:
            raise TimeoutError('Bounded ablation budget exhausted')

    def probes(stage):
        if 'first_decision_mass' not in cfg:
            return
        from posttrain.rl.diagnose import support_visible, tag_probe
        chosen = sorted(data['train'], key=lambda r: fingerprint([cfg['seed'], r['id']]))[:64]
        rows = []
        model.eval()
        for split, questions in [('train', chosen), ('dev', data['dev'])]:
            for row in questions:
                budget()
                rows.append({'split': split, 'id': row['id'],
                    'support_annotation_valid': oracle_pack(row) is not None,
                    'initial_support_visible': support_visible(row, packs[row['id']], [], tok),
                    **tag_probe(model, tok, row['question'], packs[row['id']])})
        write_json(dest / (stage + '_tag_probes.json'), rows)
        print(json.dumps({'stage': stage + '_tag_probes', 'evaluated': len(rows),
                           'seconds': time.monotonic() - started}), flush=True)

    def evaluate(current, stage, reference=None):
        rows, controls = [], []
        for row in data['dev']:
            budget()
            real = episode(current, tok, row, packs[row['id']], retrieve, data['corpus'], cfg, 'natural')
            rows.append(real)
            if reference is not None and real['trajectory']['input_ids'] != reference[row['id']]['trajectory']['input_ids']:
                write_json(dest / (stage + '-replay_failure.json'), real)
                raise RuntimeError('Deterministic replay differs: ' + stage)
            if stage.endswith('_after'):
                controls.append(episode(current, tok, row, packs[row['id']], retrieve, data['corpus'], cfg,
                    'distractor') if real['trajectory']['queries'] else real)
            if len(rows) % 16 == 0 or len(rows) == len(data['dev']):
                write_json(dest / (stage + '.json'), rows)
                print(json.dumps({'stage': stage, 'evaluated': len(rows), 'total': len(data['dev']),
                                   'seconds': time.monotonic() - started}), flush=True)
        if controls:
            write_json(dest / (stage + '_distractor.json'), controls)
        return rows

    if cfg.get('fresh_corrections'):
        from posttrain.rl.corrections import correction_study
        census = []
        for row in data['train']:
            budget()
            census.append(episode(model, tok, row, packs[row['id']], retrieve, data['corpus'], cfg, 'natural'))
            if len(census) % 16 == 0 or len(census) == len(data['train']):
                write_json(dest / 'training_rollouts.json', census)
                print(json.dumps({'stage': 'training_rollouts', 'evaluated': len(census),
                    'total': len(data['train']), 'seconds': time.monotonic() - started}), flush=True)
        if state_hash(adapter_state(model)) != spec['state_hash']:
            raise RuntimeError('Frozen training rollout collection changed weights')
        write_json(dest / 'training_rollout_record.json', {'checkpoint_state_hash': spec['state_hash'],
            'rollout_hash': fingerprint(census), 'updates_during_collection': 0, 'greedy': True})
        budget()
        study = correction_study(tok, data, census, retrieve, cfg)
        write_json(dest / 'correction_study.json', study)
        print(json.dumps({'stage': 'correction_census', **study['summary'],
            'seconds': time.monotonic() - started}), flush=True)
        if not study['summary']['ready']:
            write_json(dest / 'census_only.json', {'reason': 'Insufficient eligible corrections per category',
                'summary': study['summary'], 'training_updates': 0})
            return {'census_only': study['summary']}
        write_json(dest / 'correction_freeze.json', {'study_hash': fingerprint(study),
            'rollout_hash': fingerprint(census), 'before_development_evaluation': True,
            'checkpoint_state_hash': spec['state_hash'], 'seconds': time.monotonic() - started})

    evaluate(model, 'baseline', {r['id']: r for r in parent['evaluations'][starting_name]})
    probes('baseline')
    order = list(range(len(study['pairs'])))
    random.Random(cfg['seed']).shuffle(order)
    schedule = [order[i % len(order)] for i in range(cfg['ablation_steps'])]
    write_json(dest / 'schedule.json', [study['pairs'][i]['id'] for i in schedule])
    results = {}
    for arm, (teacher, mass) in arm_specs(cfg).items():
        directory = dest / arm
        directory.mkdir()
        seed_all(cfg['seed'])
        with frozen_weights(model, start):
            if state_hash(adapter_state(model)) != spec['state_hash']:
                raise RuntimeError('Different arm starting weights')
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['warmstart_lr'], weight_decay=0)
            logs = []
            with (directory / 'updates.jsonl').open('w') as stream:
                for step, i in enumerate(schedule):
                    budget()
                    pair = study['pairs'][i]
                    trace = Trajectory(**pair[teacher])
                    index, weights = loss_weights(tok, trace, mass)
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    logprobs = action_logprobs(model, trace)
                    # Preserve the existing token-mean control's arithmetic.
                    weighted, decision_nll, remaining_nll = supervised_loss(logprobs, index, weights)
                    loss = -logprobs.mean() if mass is None else weighted
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite SFT loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg['grad_clip'])
                    if not torch.isfinite(norm) or float(norm) <= 0:
                        raise RuntimeError('No finite nonzero SFT gradient')
                    opt.step()
                    entry = {'step': step, 'id': pair['id'], 'loss': float(loss.detach()), 'grad_norm': float(norm),
                        'action_tokens': sum(trace.action_mask), 'context_tokens': len(trace.input_ids),
                        'seconds': time.monotonic() - started}
                    if 'first_decision_mass' in cfg:
                        entry.update(teacher=teacher, decision_action_index=index,
                            decision_weight=weights[index], decision_nll=float(decision_nll.detach()),
                            remaining_nll=float(remaining_nll.detach()))
                    logs.append(entry)
                    stream.write(json.dumps(entry) + '\n'); stream.flush()
                    print(json.dumps({'stage': arm + '_sft', **entry}), flush=True)
                    if (step + 1) % 32 == 0:
                        model.save_pretrained(directory / 'partial_adapter', safe_serialization=True)
                        write_json(directory / 'partial.json', {'updates': step + 1, 'id': pair['id']})
            model.save_pretrained(directory / 'adapter', safe_serialization=True)
            torch.save({'optimizer': opt.state_dict(), 'torch_rng': torch.get_rng_state(), 'updates': len(logs)}, directory / 'training_state.pt')
            del opt
            final = adapter_state(model)
            if state_hash(final) == spec['state_hash']:
                raise RuntimeError('SFT did not change adapter tensors')
            after = evaluate(model, arm + '_after')
            probes(arm)
            fresh, _ = load_model({**cfg, 'adapter': str(directory / 'adapter')})
            if state_hash(adapter_state(fresh)) != state_hash(final):
                raise RuntimeError('Fresh base adapter reload differs')
            evaluate(fresh, arm + '_reload', {r['id']: r for r in after})
            del fresh
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            results[arm] = {'updates': len(logs), 'initial_hash': spec['state_hash'], 'final_hash': state_hash(final),
                'exact_reload': True, 'correct': sum(r['em'] for r in after),
                'action_tokens': sum(r['action_tokens'] for r in logs), 'compute_matched': False,
                'teacher': teacher, 'first_decision_mass': mass}
            write_json(directory / 'result.json', results[arm])
    write_json(dest / 'completed.json', {'arms': results, 'seconds': time.monotonic() - started,
        'performance_claim': False, 'data_hash': data['data_hash']})
    return results


def review(directory, *, expected_source_hash=None):
    """Recompute training eligibility, token masks, raw scores, and paired effects."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from posttrain.rl.diagnose import crop_passages, distractors, matched_observation
    from posttrain.rl.search_format import parse_model_turn

    root = Path(directory)
    if (root / 'hotpot-results').exists():
        root /= 'hotpot-results'
    manifest = json.loads((root / 'manifest.json').read_text())
    cfg = manifest['config']
    if expected_source_hash and cfg['source_hash'] != expected_source_hash:
        raise ValueError('Unexpected source hash')
    data = json.loads((root / 'data.json').read_text())
    train = {r['id']: r for r in data['train']}
    dev = {r['id']: r for r in data['dev']}
    if fingerprint(data['train'] + data['dev']) != data['data_hash'] or train.keys() & dev.keys():
        raise ValueError('Changed or overlapping data')
    if (train.keys() | dev.keys()) & (set(data['excluded_ids']) | set(data['reserved_audit_ids'])):
        raise ValueError('Reserved IDs were used')
    tok = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    summary = verify_study(data, cfg, tok)
    study = data['grounded_ablation']
    if cfg.get('fresh_corrections'):
        from posttrain.rl.corrections import correction_study, audit_correction
        from posttrain.rl.repair import make_environment
        fallback, _ = make_environment(data, cfg, tok)
        retrieve, _ = frozen_retrieval(data['diagnostic_parent'], data['corpus'], tok, cfg, fallback)
        census = json.loads((root / 'training_rollouts.json').read_text())
        study = correction_study(tok, data, census, retrieve, cfg)
        if study != json.loads((root / 'correction_study.json').read_text()):
            raise ValueError('Fresh correction census differs')
        record = json.loads((root / 'training_rollout_record.json').read_text())
        starting_spec = next(s for s in data['diagnostic_parent']['adapters'] if s['name'] == cfg['starting_adapter_name'])
        if record != {'checkpoint_state_hash': starting_spec['state_hash'], 'rollout_hash': fingerprint(census),
                       'updates_during_collection': 0, 'greedy': True}:
            raise ValueError('Training collection checkpoint or rollout record differs')
        if not study['summary']['ready']:
            if not (root / 'census_only.json').exists() or any((root / arm).exists() for arm in arm_specs(cfg)):
                raise ValueError('Ineligible census entered training')
        else:
            freeze = json.loads((root / 'correction_freeze.json').read_text())
            if freeze['study_hash'] != fingerprint(study) or freeze['rollout_hash'] != fingerprint(census) or not freeze['before_development_evaluation'] or freeze['checkpoint_state_hash'] != starting_spec['state_hash']:
                raise ValueError('Correction freeze differs')
        by_id = {r['id']: r for r in census}
        for p in study['pairs']:
            audit_correction(tok, data, p['correction'], by_id[p['id']]['trajectory'], retrieve, cfg)
        summary = study['summary']
    pairs = study['pairs']
    parent = data['diagnostic_parent']
    packs = parent['evidence_packs']
    docs = {p['title']: p for p in data['corpus']}

    def predictions(stage, *, control=False, split='dev'):
        truth_rows = dev if split == 'dev' else train
        rows = json.loads((root / (stage + '.json')).read_text())
        if [r['id'] for r in rows] != list(truth_rows):
            raise ValueError('Evaluation IDs changed')
        for row in rows:
            truth = truth_rows[row['id']]
            ep = row['trajectory']
            prefix = tok.encode(_render_prompt(tok, tok, search_prompt(truth['question'], packs[row['id']])), add_special_tokens=False)
            if ep['input_ids'][:ep['turns'][0]['start']] != prefix:
                raise ValueError('Evaluation prompt changed')
            mask = [0] * len(ep['input_ids'])
            queries = []
            for turn in ep['turns']:
                start, end = turn['start'], turn['end']
                if not 0 < start < end <= len(mask) or tok.decode(ep['input_ids'][start:end], skip_special_tokens=True) != turn['text']:
                    raise ValueError('Raw evaluation action differs')
                mask[start:end] = [1] * (end - start)
                parsed = parse_model_turn(turn['text'])
                if parsed['kind'] == 'search' and len(queries) < cfg['max_searches'] and len(queries) < len(row['observations']):
                    queries.append(parsed['query'])
            if mask != ep['action_mask'] or len(mask) > cfg['max_context'] or ep['queries'] != queries:
                raise ValueError('Evaluation mask, query, or budget differs')
            if ep['stop_reason'] == 'answer':
                parsed = parse_model_turn(ep['turns'][-1]['text'])
                if parsed['kind'] != 'answer' or parsed['answer'] != ep['final_answer']:
                    raise ValueError('Raw final answer differs')
            elif ep['final_answer']:
                raise ValueError('Unfinished generation received an answer')
            if row['gold'] != truth['answer'] or row['prediction'] != ep['final_answer'] or row['em'] != exact_match(row['prediction'], truth['answer']) or abs(row['f1'] - token_f1(row['prediction'], truth['answer'])) > 1e-8:
                raise ValueError('Raw evaluation scores differ')
            if [o['query'] for o in row['observations']] != ep['queries']:
                raise ValueError('Observation queries differ')
            for i, obs in enumerate(row['observations']):
                real = crop_passages(tok, [docs[t] for t in obs['real_titles']], cfg['passage_tokens'])
                ids = observation_ids(tok, real, cfg['max_observation_tokens'])
                used = real
                if control:
                    used = crop_passages(tok, distractors(data['corpus'], row['id'], obs['query'],
                        {p['title'] for p in real + packs[row['id']]}, cfg['k']), cfg['passage_tokens'])
                expected = matched_observation(tok, used, ids) if control else ids
                offset = ep['turns'][i]['end']
                if obs['real_ids'] != ids or obs['used_ids'] != expected or obs['used_titles'] != [p['title'] for p in used] or ep['input_ids'][offset:offset + len(expected)] != expected:
                    raise ValueError('Evidence intervention differs')
        return rows

    starting_name = cfg.get('starting_adapter_name', 'sft128')
    spec = next(s for s in parent['adapters'] if s['name'] == starting_name)
    import hashlib
    if hashlib.sha256((root / 'starting_adapter/adapter_model.safetensors').read_bytes()).hexdigest() != spec['weights']['sha256']:
        raise ValueError('Starting adapter bytes changed')
    initial_state = load_file(root / 'starting_adapter/adapter_model.safetensors')
    initial_named = {k.replace('.lora_A.', '.lora_A.default.').replace('.lora_B.', '.lora_B.default.'): v for k, v in initial_state.items()}
    if state_hash(initial_named) != spec['state_hash']:
        raise ValueError('Starting adapter state differs')
    if cfg.get('fresh_corrections'):
        predictions('training_rollouts', split='train')
        if not study['summary']['ready']:
            return {'source_hash': cfg['source_hash'], 'census_only': True, 'curation': study['summary'],
                    'training_updates': 0, 'performance_claim': False}
    baseline = predictions('baseline')
    reference = {r['id']: r for r in parent['evaluations'][starting_name]}
    if any(r['trajectory']['input_ids'] != reference[r['id']]['trajectory']['input_ids'] for r in baseline):
        raise ValueError('Starting checkpoint did not reproduce the parent')
    order = list(range(len(pairs)))
    random.Random(cfg['seed']).shuffle(order)
    schedule = [pairs[order[i % len(order)]] for i in range(cfg['ablation_steps'])]
    if json.loads((root / 'schedule.json').read_text()) != [p['id'] for p in schedule]:
        raise ValueError('Training question order changed')
    final_weights, arms, all_after = {}, {}, {}
    specs = arm_specs(cfg)
    for arm, (teacher, mass) in specs.items():
        directory = root / arm
        logs = [json.loads(line) for line in (directory / 'updates.jsonl').read_text().splitlines()]
        if len(logs) != cfg['ablation_steps']:
            raise ValueError('Incomplete SFT updates')
        saved = torch.load(directory / 'training_state.pt', map_location='cpu', weights_only=True)
        steps = {int(v['step'].item()) for v in saved['optimizer']['state'].values()}
        if saved['updates'] != len(logs) or steps != {len(logs)}:
            raise ValueError('Adam optimizer step counts differ from the training log')
        for step, (entry, pair) in enumerate(zip(logs, schedule)):
            trace = pair[teacher]
            if entry['step'] != step or entry['id'] != pair['id'] or entry['action_tokens'] != sum(trace['action_mask']) or entry['context_tokens'] != len(trace['input_ids']):
                raise ValueError('SFT examples, masks, or order changed')
            if not math.isfinite(entry['loss']) or not math.isfinite(entry['grad_norm']) or entry['grad_norm'] <= 0:
                raise ValueError('Invalid SFT loss or gradient')
            if 'first_decision_mass' in cfg:
                index, weights = loss_weights(tok, Trajectory(**trace), mass)
                if entry['teacher'] != teacher or entry['decision_action_index'] != index or abs(entry['decision_weight'] - weights[index]) > 1e-8:
                    raise ValueError('First decision loss allocation differs')
                d, other = entry['decision_nll'], entry['remaining_nll']
                expected = weights[index] * d + (1 - weights[index]) * other
                if not all(math.isfinite(x) and x >= 0 for x in [d, other]) or abs(expected - entry['loss']) > 2e-5 * max(1, abs(expected)):
                    raise ValueError('Recorded decision and remaining losses do not sum to the objective')
        state = load_file(directory / 'adapter/adapter_model.safetensors')
        named = {k.replace('.lora_A.', '.lora_A.default.').replace('.lora_B.', '.lora_B.default.'): v for k, v in state.items()}
        final_weights[arm] = state
        result = json.loads((directory / 'result.json').read_text())
        if result['initial_hash'] != spec['state_hash'] or result['final_hash'] != state_hash(named) or result['final_hash'] == spec['state_hash'] or result['updates'] != len(logs):
            raise ValueError('Adapter hashes or update counts differ')
        after, reload, control = predictions(arm + '_after'), predictions(arm + '_reload'), predictions(arm + '_after_distractor', control=True)
        if [r['trajectory']['input_ids'] for r in after] != [r['trajectory']['input_ids'] for r in reload]:
            raise ValueError('Fresh base reload outputs changed')
        for real, other in zip(after, control):
            end = real['trajectory']['turns'][0]['end']
            if real['trajectory']['input_ids'][:end] != other['trajectory']['input_ids'][:end]:
                raise ValueError('Evidence control changed the first action')
            if not real['trajectory']['queries'] and real != other:
                raise ValueError('No-search control changed')
        def contrast(a, b):
            return {**paired_bootstrap_delta([r['em'] for r in a], [r['em'] for r in b]),
                'gained_ids': [y['id'] for x, y in zip(a, b) if y['em'] > x['em']],
                'lost_ids': [y['id'] for x, y in zip(a, b) if y['em'] < x['em']]}
        subset = [i for i, r in enumerate(after) if r['trajectory']['queries']]
        arms[arm] = {'updates': len(logs), 'correct': sum(r['em'] for r in after), 'n': len(after),
            'searched': len(subset), 'search_calls': sum(len(r['trajectory']['queries']) for r in after),
            'second_search_questions': sum(len(r['trajectory']['queries']) > 1 for r in after),
            'correct_searched': sum(after[i]['em'] for i in subset),
            'stop_reasons': dict(Counter(r['trajectory']['stop_reason'] for r in after)),
            'action_tokens': sum(r['action_tokens'] for r in logs),
            'context_tokens': sum(r['context_tokens'] for r in logs), 'initial_hash': spec['state_hash'],
            'final_hash': result['final_hash'], 'exact_reload_outputs': True,
            'vs_baseline': contrast(baseline, after), 'real_vs_distractor': contrast(control, after),
            'real_vs_distractor_searched': contrast([control[i] for i in subset], [after[i] for i in subset]) if subset else None}
        if cfg.get('fresh_corrections'):
            arms[arm]['changed_training_updates'] = sum(p[teacher] != p['ordinary'] for p in schedule)
            arms[arm]['trained_search_continuations_after_existing_search'] = sum(
                p[teacher] != p['ordinary'] and bool(p['correction']['previous_queries'])
                and bool(p['correction']['trajectory']['queries']) for p in schedule)
        all_after[arm] = after
    completed = json.loads((root / 'completed.json').read_text())
    if set(completed['arms']) != set(arms) or completed['data_hash'] != data['data_hash']:
        raise ValueError('Completion marker differs')
    control = next(iter(specs))
    for intervention in list(specs)[1:]:
        if all(torch.equal(v, final_weights[intervention][k]) for k, v in final_weights[control].items()):
            raise ValueError('The supposedly different interventions have identical final weights')
    probe_summary = {}
    if 'first_decision_mass' in cfg:
        from posttrain.rl.diagnose import support_visible
        probe_ids = [('train', r['id']) for r in sorted(data['train'],
            key=lambda r: fingerprint([cfg['seed'], r['id']]))[:64]] + [('dev', r['id']) for r in data['dev']]
        for stage in ['baseline', *specs]:
            rows = json.loads((root / (stage + '_tag_probes.json')).read_text())
            if [(r['split'], r['id']) for r in rows] != probe_ids:
                raise ValueError('Tag probe IDs changed')
            for r in rows:
                truth = (train if r['split'] == 'train' else dev)[r['id']]
                if r['support_annotation_valid'] != (oracle_pack(truth) is not None) or r['initial_support_visible'] != support_visible(truth, packs[r['id']], [], tok):
                    raise ValueError('Tag probe support classification differs')
                for name in ['search', 'answer']:
                    v = r[name]
                    if v['token_ids'] != tok.encode('<' + name + '>', add_special_tokens=False) or len(v['logprobs']) != len(v['token_ids']) or not all(math.isfinite(p) and p <= 0 for p in v['logprobs']) or abs(sum(v['logprobs']) - v['logp']) > 1e-7:
                        raise ValueError('Tag probe token probabilities differ')
                if abs(r['log_odds_search_over_answer'] - (r['search']['logp'] - r['answer']['logp'])) > 1e-7:
                    raise ValueError('Tag probe log odds differ')
            probe_summary[stage] = {}
            for split in ['train', 'dev']:
                for visible in [False, True]:
                    values = [r['log_odds_search_over_answer'] for r in rows
                        if r['split'] == split and r['support_annotation_valid'] and r['initial_support_visible'] == visible]
                    probe_summary[stage][f'{split}_support_visible_{visible}'] = {'n': len(values),
                        'search_tag_preferred': sum(x > 0 for x in values),
                        'mean_log_odds': sum(values) / len(values) if values else None}
    comparisons = ({name + '_vs_ordinary': contrast(all_after['ordinary'], all_after[name])
        for name in ['answer_repair', 'search_continuation']} if cfg.get('fresh_corrections') else
        {('decision_vs_token_mean' if 'first_decision_mass' in cfg else 'grounded_vs_original'):
         contrast(all_after[control], all_after[intervention])})
    return {'source_hash': cfg['source_hash'], 'data_hash': data['data_hash'], 'curation': summary,
        'changed_training_updates': len(schedule) if 'first_decision_mass' in cfg else sum(p['changed'] for p in schedule),
        'identical_training_token_sequences': 'first_decision_mass' in cfg, 'equal_question_order_and_updates': True,
        'compute_matched': False, 'baseline_correct': sum(r['em'] for r in baseline), 'arms': arms,
        **comparisons,
        'tag_probes': probe_summary,
        'performance_claim': False, 'final_test_loaded': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--expected-source-hash')
    args = parser.parse_args()
    print(json.dumps(review(args.directory, expected_source_hash=args.expected_source_hash), indent=2))

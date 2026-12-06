"""Training-only rollout diagnostics; no teacher targets or optimizer updates."""
from collections import Counter
import re

from posttrain.eval.metrics import normalize_answer
from posttrain.rl.access import fingerprint
from posttrain.rl.diagnose import oracle_pack
from posttrain.rl.grounded import literal
from posttrain.rl.trajectory import observation, observation_ids, group_advantages


def sample_plan(rows, cfg):
    selected = sorted(rows, key=lambda r: fingerprint(['training-census', cfg['seed'], r['id']]))[:cfg['sample_questions']]
    return [{'id': row['id'], 'seeds': [int(fingerprint(['rollout', cfg['seed'], row['id'], i])[:8], 16) % (2**31)
            for i in range(cfg['num_generations'])]} for row in selected]


def validate_training(data, cfg):
    ids = [r['id'] for r in data['train']]
    hashes = [fingerprint(normalize_answer(r['question'])) for r in data['train']]
    if data['dev'] or len(ids) != cfg['train_rows'] or len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
        raise ValueError('Census requires unique training rows and no development questions')
    if set(ids) & (set(data['excluded_ids']) | set(data['reserved_audit_ids'])):
        raise ValueError('Training IDs overlap held-out or reserved questions')
    if set(hashes) & set(data['excluded_question_hashes']) or fingerprint(data['train']) != data['data_hash']:
        raise ValueError('Training question content overlaps held-out data or changed')
    if not 0 < cfg['sample_questions'] <= len(ids) or cfg['num_generations'] < 2:
        raise ValueError('Invalid fixed sampled-group design')


def supporting_sentences(row):
    if oracle_pack(row) is None:
        return None
    paragraphs = {p['title']: p['sentences'] for p in row['paragraphs']}
    return [normalize_answer(paragraphs[f['title']][f['sent_id']]) for f in row['supporting_facts']]


def fact_ids(row, evidence):
    sentences = supporting_sentences(row)
    if sentences is None or any(not s for s in sentences):
        return None
    text = normalize_answer(evidence)
    return {i for i, sentence in enumerate(sentences) if sentence in text}


def annotation_quality(row, full, prefixes):
    """Flags are triage proxies, never automatic relabeling or exclusions."""
    sentences = supporting_sentences(row)
    if sentences is None:
        return {'valid_indices': False, 'flags': ['invalid_support_indices'], 'facts': []}
    paragraphs = {p['title']: p['sentences'] for p in row['paragraphs']}
    facts, flags = [], []
    if any(not s for s in sentences): flags.append('empty_support_sentence')
    if len(set((f['title'], f['sent_id']) for f in row['supporting_facts'])) != len(sentences): flags.append('duplicate_support_indices')
    raw_support = ' '.join(paragraphs[f['title']][f['sent_id']] for f in row['supporting_facts'])
    if re.search(r'\bnot\b|\bnever\b|rather than|instead of|\bunlike\b', raw_support, re.I):
        flags.append('negation_or_contrast_in_support_review_proxy')
    answer = normalize_answer(row['answer'])
    if answer not in ['yes', 'no'] and answer not in normalize_answer(raw_support):
        flags.append('answer_not_literal_in_support_review_proxy')
    for i, (fact, sentence) in enumerate(zip(row['supporting_facts'], sentences)):
        full_present = bool(sentence) and sentence in full.get(fact['title'], '')
        own_prefix = bool(sentence) and sentence in prefixes.get(fact['title'], '')
        any_prefix = own_prefix or (bool(sentence) and any(sentence in text for text in prefixes.values()))
        facts.append({'index': i, **fact, 'full_source_present': full_present,
                      'source_prefix_present': own_prefix, 'any_prefix_present': any_prefix})
    if any(not f['full_source_present'] for f in facts): flags.append('support_not_in_full_source_document')
    if any(not f['any_prefix_present'] for f in facts): flags.append('support_unavailable_in_all_retained_prefixes')
    return {'valid_indices': True, 'flags': sorted(set(flags)), 'facts': facts}


def episode_diagnosis(row, item, initial, tok, quality):
    text = observation(initial)
    initial_ids = fact_ids(row, text)
    previous_queries, previous_observations, queries = set(), set(), []
    for obs in item['observations']:
        before = fact_ids(row, text)
        decoded = tok.decode(obs['used_ids'], skip_special_tokens=True)
        text += '\n' + decoded
        after = fact_ids(row, text)
        key = normalize_answer(obs['query']); obs_hash = fingerprint(obs['used_ids'])
        queries.append({'query': obs['query'], 'placeholder_query': key == 'query',
            'repeated_query': key in previous_queries, 'repeated_observation': obs_hash in previous_observations,
            'gained_fact_ids': sorted(after - before) if before is not None and after is not None else None,
            'titles': obs['real_titles']})
        previous_queries.add(key); previous_observations.add(obs_hash)
    final_ids = fact_ids(row, text)
    selected_titles = {p['title'] for p in initial} | {t for o in item['observations'] for t in o['real_titles']}
    gaps = []
    for f in quality['facts']:
        if final_ids is not None and f['index'] in final_ids: cause = 'visible'
        elif not f['full_source_present']: cause = 'corpus_mismatch'
        elif not f['any_prefix_present']: cause = 'unavailable_in_retained_prefixes'
        elif f['title'] not in selected_titles: cause = 'document_not_selected'
        elif not f['source_prefix_present']: cause = 'selected_document_prefix_gap'
        else: cause = 'observation_cap'
        gaps.append({**f, 'cause': cause})
    complete = final_ids is not None and len(final_ids) == len(row['supporting_facts'])
    return {'id': row['id'], 'em': item['em'], 'f1': item['f1'], 'stop': item['trajectory']['stop_reason'],
        'initial_fact_ids': sorted(initial_ids) if initial_ids is not None else None,
        'final_fact_ids': sorted(final_ids) if final_ids is not None else None,
        'initial_complete': initial_ids is not None and len(initial_ids) == len(row['supporting_facts']),
        'final_complete': complete, 'queries': queries, 'fact_gaps': gaps,
        'action_tokens': sum(item['trajectory']['action_mask']),
        'context_tokens': len(item['trajectory']['input_ids']) - sum(item['trajectory']['action_mask']),
        'answer_given_visible_support_but_em_wrong': complete and not item['em'],
        'new_evidence_but_em_wrong': any(q['gained_fact_ids'] for q in queries) and not item['em']}


def reward_group_diagnosis(group, diagnoses):
    em = [r['em'] for r in group]
    f1 = [r['f1'] for r in group]
    floor = [r['f1'] if r['f1'] > 0 else .1 if r['trajectory']['stop_reason'] == 'answer' else 0 for r in group]
    progress = [len(set(d['final_fact_ids']) - set(d['initial_fact_ids'])) / max(1, len(d['fact_gaps']))
                if d['final_fact_ids'] is not None else None for d in diagnoses]
    variable = lambda values: max(values) - min(values) > 1e-8
    return {'id': group[0]['id'], 'em': em, 'f1': f1, 'f1_answer_floor': floor,
            'em_advantages': group_advantages(em), 'f1_advantages': group_advantages(f1),
            'floor_advantages': group_advantages(floor), 'new_fact_fraction': progress,
            'em_variable': variable(em), 'f1_variable': variable(f1), 'floor_variable': variable(floor),
            'all_em_zero': all(v == 0 for v in em), 'all_em_one': all(v == 1 for v in em),
            'evidence_progress_variable': None if None in progress else variable(progress),
            'interpretation': 'Offline reward-signal comparison. No optimizer update or evidence-use benefit is established.'}


def reachable_queries(row, item, initial, env, tok, cfg):
    """Probe public literal title candidates locally, without generating answers.

    Labels score probes after candidate selection. The bounded candidate pool is
    not an exhaustive reachability proof. No candidate is injected into a model.
    """
    evidence = observation(initial) + '\n'.join(tok.decode(o['used_ids'], skip_special_tokens=True) for o in item['observations'])
    visible = row['question'] + '\n' + evidence
    existing = {normalize_answer(q) for q in item['trajectory']['queries']}
    candidates = [title for title in env.docs if literal(title, visible) and normalize_answer(title) not in existing]
    candidates.sort(key=lambda q: fingerprint(['census-query-probe', cfg['seed'], row['id'], q]))
    before = fact_ids(row, evidence)
    probes = []
    for query in candidates[:cfg['candidate_query_cap']]:
        passages = env.pack(row['question'], query, 'prefix')
        ids = observation_ids(tok, passages, cfg['max_observation_tokens'])
        after = fact_ids(row, evidence + '\n' + tok.decode(ids, skip_special_tokens=True))
        action_tokens = len(tok.encode('<search>' + query + '</search>', add_special_tokens=False))
        slots = cfg['max_searches'] - len(item['trajectory']['queries'])
        room = (item['trajectory']['turns'][-1]['start'] + action_tokens + len(ids) + cfg['max_new_tokens'] < cfg['max_context'])
        probes.append({'query': query, 'query_equals_gold': normalize_answer(query) == normalize_answer(row['answer']),
            'gained_fact_ids': sorted(after - before) if before is not None and after is not None else None,
            'titles': [p['title'] for p in passages], 'observation_hash': fingerprint(ids),
            'action_tokens': action_tokens, 'actionable_under_remaining_budgets': slots > 0 and room and action_tokens <= cfg['max_new_tokens']})
    return {'id': row['id'], 'public_literal_candidates': len(candidates), 'probes': probes,
            'remaining_searches': cfg['max_searches'] - len(item['trajectory']['queries']),
            'candidate_cap': cfg['candidate_query_cap'], 'no_gain_is_not_proof_of_unreachability': True}


def analyze(data, greedy, groups, initial, env, tok, cfg, *, controls=None):
    validate_training(data, cfg)
    if [e['id'] for e in greedy] != [r['id'] for r in data['train']]:
        raise ValueError('Greedy census IDs or order differ')
    plan = sample_plan(data['train'], cfg)
    if [g['id'] for g in groups] != [p['id'] for p in plan]:
        raise ValueError('Sampled census question selection differs')
    full = {p['title']: normalize_answer(p['text']) for p in data['corpus']}
    prefixes = {p['title']: normalize_answer(p['text']) for p in data['prefix_corpus']}
    qualities, diagnoses, probes = [], [], []
    by_id = {r['id']: r for r in data['train']}
    for truth, item in zip(data['train'], greedy):
        quality = annotation_quality(truth, full, prefixes)
        qualities.append({'id': truth['id'], **quality})
        diagnoses.append(episode_diagnosis(truth, item, initial[truth['id']], tok, quality))
        probes.append(reachable_queries(truth, item, initial[truth['id']], env, tok, cfg))
    q_by_id = {q['id']: q for q in qualities}
    rewards, sampled_diagnoses = [], []
    for group, spec in zip(groups, plan):
        if group['seeds'] != spec['seeds'] or len(group['episodes']) != cfg['num_generations'] or any(e['id'] != group['id'] for e in group['episodes']):
            raise ValueError('Sample group seeds or membership differ')
        truth = by_id[group['id']]
        ds = [episode_diagnosis(truth, e, initial[truth['id']], tok, q_by_id[truth['id']]) for e in group['episodes']]
        sampled_diagnoses.extend(ds)
        rewards.append(reward_group_diagnosis(group['episodes'], ds))
    query_rows = [q for d in diagnoses for q in d['queries']]
    summary = {'training_questions': len(greedy), 'greedy_correct': sum(e['em'] for e in greedy),
        'greedy_mean_f1': sum(e['f1'] for e in greedy) / len(greedy),
        'greedy_searched_questions': sum(bool(e['trajectory']['queries']) for e in greedy),
        'greedy_search_calls': len(query_rows), 'greedy_second_search_questions': sum(len(d['queries']) > 1 for d in diagnoses),
        'greedy_stops': dict(Counter(d['stop'] for d in diagnoses)),
        'queries_with_fact_gain': sum(bool(q['gained_fact_ids']) for q in query_rows),
        'placeholder_queries': sum(q['placeholder_query'] for q in query_rows),
        'repeated_queries': sum(q['repeated_query'] for q in query_rows),
        'repeated_observations': sum(q['repeated_observation'] for q in query_rows),
        'valid_support_indices': sum(q['valid_indices'] for q in qualities),
        'annotation_flags': dict(Counter(flag for q in qualities for flag in q['flags'])),
        'missing_fact_causes': dict(Counter(f['cause'] for d in diagnoses for f in d['fact_gaps'] if f['cause'] != 'visible')),
        'wrong_with_visible_complete_support': sum(d['answer_given_visible_support_but_em_wrong'] for d in diagnoses),
        'wrong_despite_new_annotated_facts': sum(d['new_evidence_but_em_wrong'] for d in diagnoses),
        'incomplete_support_without_search': sum(d['final_fact_ids'] is not None and not d['final_complete'] and not d['queries'] for d in diagnoses),
        'questions_with_actionable_nonanswer_literal_probe_gain': sum(any(p['gained_fact_ids'] and not p['query_equals_gold'] and p['actionable_under_remaining_budgets'] for p in row['probes']) for row in probes),
        'sampled_groups': len(groups), 'sampled_episodes': sum(len(g['episodes']) for g in groups),
        'sampled_correct': sum(d['em'] for d in sampled_diagnoses),
        'sampled_stops': dict(Counter(d['stop'] for d in sampled_diagnoses)),
        'sampled_searched_episodes': sum(bool(d['queries']) for d in sampled_diagnoses),
        'sampled_search_calls': sum(len(d['queries']) for d in sampled_diagnoses),
        'sampled_wrong_despite_new_annotated_facts': sum(d['new_evidence_but_em_wrong'] for d in sampled_diagnoses),
        'reward_signal_groups': {key: sum(g[key] is True for g in rewards) for key in ['em_variable', 'f1_variable', 'floor_variable', 'all_em_zero', 'all_em_one', 'evidence_progress_variable']},
        'em_tied_but_f1_variable_groups': sum(not g['em_variable'] and g['f1_variable'] for g in rewards),
        'f1_tied_but_floor_variable_groups': sum(not g['f1_variable'] and g['floor_variable'] for g in rewards),
        'training_updates': 0, 'development_questions_evaluated': 0}
    evidence_contrast = None
    if controls is not None:
        from posttrain.rl.diagnose import paired_contrast
        if [r['id'] for r in controls] != [p['id'] for p in plan]: raise ValueError('Evidence-control IDs differ')
        greedy_by_id = {r['id']: r for r in greedy}
        real = [greedy_by_id[r['id']] for r in controls]
        searched = [i for i, r in enumerate(real) if r['trajectory']['queries']]
        evidence_contrast = {'fixed_training_questions': len(real), 'searched_questions': len(searched),
            'real_correct': sum(r['em'] for r in real), 'distractor_correct': sum(r['em'] for r in controls),
            'real_minus_distractor': paired_contrast(controls, real),
            'real_minus_distractor_searched': paired_contrast([controls[i] for i in searched], [real[i] for i in searched]) if searched else None}
    return {'summary': summary, 'training_evidence_control': evidence_contrast, 'annotation_quality': qualities, 'greedy_diagnoses': diagnoses,
            'offline_public_query_probes': probes, 'sampled_reward_signals': rewards,
            'limits': 'Training-only census, not an accuracy gain. Literal facts and lexical flags are proxies. Candidate probes are bounded, label-scored after public candidate selection, not generated rollouts or approved teacher targets. No new reward has been trained.'}

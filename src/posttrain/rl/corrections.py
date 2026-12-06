"""Completion-only corrections of failed training episodes, never development data."""
from __future__ import annotations

from posttrain.eval.metrics import exact_match
from posttrain.generate.run import _render_prompt
from posttrain.rl.diagnose import oracle_pack
from posttrain.rl.grounded import best_grounded_query, visible_facts
from posttrain.rl.repair import fingerprint
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import Trajectory, observation, observation_ids, search_prompt


def correction_study(tok, data, episodes, retrieve, cfg):
    """Freeze error-conditioned, paired training arms before development scoring."""
    from collections import Counter
    if [e['id'] for e in episodes] != [r['id'] for r in data['train']]:
        raise ValueError('Fresh rollout census must cover every training ID in order')
    ordinary = {p['id']: p['grounded'] for p in data['grounded_ablation']['pairs']}
    audit, pairs = [], []
    for e in episodes:
        built, reason = correction_trace(tok, data, e['id'], e['trajectory'], retrieve, cfg)
        changed = (built is not None and e['id'] in ordinary and any(
            built['trajectory'][k] != ordinary[e['id']][k] for k in ['input_ids', 'action_mask']))
        entry = {'id': e['id'], 'reason': reason, 'ordinary_available': e['id'] in ordinary,
                 'selected': changed}
        audit.append(entry)
        if entry['selected']:
            trace = built['trajectory']
            pairs.append({'id': e['id'], 'ordinary': ordinary[e['id']],
                'answer_repair': trace if reason == 'answer_repair' else ordinary[e['id']],
                'search_continuation': trace if reason == 'search_continuation' else ordinary[e['id']],
                'correction': built, 'reason': reason, 'changed': True})
    counts = Counter(p['reason'] for p in pairs)
    minimum = cfg.get('min_corrections_per_kind', 4)
    return {'pairs': pairs, 'audit': audit, 'summary': {
        'training_questions': len(episodes), 'reasons_all_training': dict(Counter(r['reason'] for r in audit)),
        'eligible_without_ordinary_demonstration': sum(r['reason'] in ['answer_repair', 'search_continuation']
            and not r['ordinary_available'] for r in audit),
        'eligible_identical_to_ordinary': sum(r['reason'] in ['answer_repair', 'search_continuation']
            and r['ordinary_available'] and not r['selected'] for r in audit),
        'paired_questions': len(pairs), 'selected_categories': dict(counts),
        'second_search_corrections': sum(bool(p['correction']['previous_queries'])
            and bool(p['correction']['trajectory']['queries']) for p in pairs),
        'ready': all(counts[k] >= minimum for k in ['answer_repair', 'search_continuation']),
        'minimum_per_kind': minimum,
        'selection': 'Training errors with a verified correction and an existing grounded ordinary demonstration; all rejected IDs retained.'}}


def audit_correction(tok, data, item, source, retrieve, cfg):
    """Check a constructed target independently of the correction selector."""
    from posttrain.rl.grounded import literal
    from posttrain.eval.metrics import normalize_answer
    truth = next((r for r in data['train'] if r['id'] == item['id']), None)
    if truth is None or item['id'] in {r['id'] for r in data['dev']} | set(data['reserved_audit_ids']) | set(data['excluded_ids']):
        raise ValueError('Correction audit found a non-training ID')
    trace = Trajectory(**item['trajectory'])
    cut = item['source_prefix_tokens']
    if (item['source_episode_hash'] != fingerprint(source) or cut != source['turns'][-1]['start']
            or trace.input_ids[:cut] != source['input_ids'][:cut] or any(trace.action_mask[:cut])
            or not len(trace.input_ids) == len(trace.action_mask) <= cfg['max_context']):
        raise ValueError('Correction prefix or mask differs')
    evidence = observation(data['diagnostic_parent']['evidence_packs'][item['id']])
    for a, b in zip(source['turns'][:-1], source['turns'][1:]):
        evidence += '\n' + tok.decode(source['input_ids'][a['end']:b['start']], skip_special_tokens=True)
    expected_mask = [0] * len(trace.input_ids)
    cursor, queries, titles = cut, [], []
    for i, turn in enumerate(trace.turns):
        start, end = turn['start'], turn['end']
        if start != cursor or not 0 < end - start <= cfg['max_new_tokens'] or end > len(trace.input_ids):
            raise ValueError('Correction action bounds differ')
        expected_mask[start:end] = [1] * (end - start)
        decoded = tok.decode(trace.input_ids[start:end], skip_special_tokens=True)
        parsed = parse_model_turn(decoded)
        if parsed['kind'] != turn['kind']:
            raise ValueError('Correction action kind differs')
        if parsed['kind'] == 'search':
            query = parsed['query']
            if (not literal(query, tok.decode(trace.input_ids[:start], skip_special_tokens=True))
                    or query in source['queries'] + queries
                    or normalize_answer(query) == normalize_answer(truth['answer'])):
                raise ValueError('Correction query is unavailable or repeated')
            before = visible_facts(truth, evidence)
            more = retrieve(query)
            ids = observation_ids(tok, more, cfg['max_observation_tokens'])
            if i + 1 == len(trace.turns) or trace.input_ids[end:trace.turns[i + 1]['start']] != ids:
                raise ValueError('Correction observation differs')
            evidence += '\n' + tok.decode(ids, skip_special_tokens=True)
            if not visible_facts(truth, evidence) - before:
                raise ValueError('Correction search added no supporting sentence')
            queries.append(query)
            titles.extend(p['title'] for p in more)
            cursor = trace.turns[i + 1]['start']
        else:
            if i != len(trace.turns) - 1 or not exact_match(parsed['answer'], truth['answer']):
                raise ValueError('Correction answer differs')
            if tok.eos_token_id is not None and trace.input_ids[-1] != tok.eos_token_id:
                raise ValueError('Correction answer lacks EOS')
            cursor = end
    if (cursor != len(trace.input_ids) or expected_mask != trace.action_mask
            or queries != trace.queries or titles != trace.retrieved_titles
            or len(queries) + len(source['queries']) > cfg['max_searches']):
        raise ValueError('Correction history, mask or search budget differs')
    if len(visible_facts(truth, evidence)) != len(truth['supporting_facts']):
        raise ValueError('Correction answer lacks complete supporting evidence')


def correction_trace(tok, data, question_id, episode, retrieve, cfg):
    """Keep a failed training prefix verbatim and teach a verified continuation.

    Supporting labels rank available queries only during dataset construction.
    Old rollouts can test construction but are not on-policy for a new checkpoint.
    """
    train = {r['id']: r for r in data['train']}
    forbidden = set(data.get('reserved_audit_ids', [])) | set(data.get('excluded_ids', []))
    forbidden.update(r['id'] for r in data['dev'])
    if question_id not in train or question_id in forbidden:
        raise ValueError('Corrections accept training IDs only')
    row = train[question_id]
    source = Trajectory(**episode)
    if len(source.input_ids) != len(source.action_mask) or not source.turns:
        raise ValueError('Misaligned source episode')
    if source.stop_reason != 'answer' or source.turns[-1]['kind'] != 'answer':
        return None, 'source_not_answered'
    last = source.turns[-1]
    if not 0 < last['start'] < last['end'] == len(source.input_ids):
        raise ValueError('Invalid final action bounds')
    parsed = parse_model_turn(tok.decode(source.input_ids[last['start']:last['end']], skip_special_tokens=True))
    if parsed['kind'] != 'answer' or parsed['answer'] != source.final_answer:
        raise ValueError('Source answer differs from its tokens')
    if not all(source.action_mask[last['start']:last['end']]):
        raise ValueError('Source answer is not an action')
    prefix = source.input_ids[:last['start']]
    initial = data['diagnostic_parent']['evidence_packs'][question_id]
    prompt = tok.encode(_render_prompt(tok, tok, search_prompt(row['question'], initial)), add_special_tokens=False)
    cursor = len(prompt)
    if prefix[:cursor] != prompt or any(source.action_mask[:cursor]):
        raise ValueError('Source prompt differs from frozen training evidence')
    evidence = observation(initial)
    previous, titles = [], []
    for turn, following in zip(source.turns[:-1], source.turns[1:]):
        start, end = turn['start'], turn['end']
        if start != cursor or not start < end <= following['start']:
            raise ValueError('Source turn bounds differ')
        action = parse_model_turn(tok.decode(prefix[start:end], skip_special_tokens=True))
        if turn['kind'] != 'search' or action['kind'] != 'search' or not all(source.action_mask[start:end]):
            raise ValueError('Invalid source search action')
        more = retrieve(action['query'])
        ids = observation_ids(tok, more, cfg['max_observation_tokens'])
        if prefix[end:following['start']] != ids or any(source.action_mask[end:following['start']]):
            raise ValueError('Source observation differs from frozen retrieval')
        previous.append(action['query'])
        titles.extend(p['title'] for p in more)
        evidence += '\n' + tok.decode(ids, skip_special_tokens=True)
        cursor = following['start']
    if cursor != len(prefix) or previous != source.queries or titles != source.retrieved_titles:
        raise ValueError('Source search history differs')
    if len(previous) > cfg['max_searches']:
        raise ValueError('Source exceeds search allowance')
    if exact_match(source.final_answer, row['answer']):
        return None, 'already_correct'
    if oracle_pack(row) is None:
        return None, 'invalid_support_annotation'
    facts = visible_facts(row, evidence)
    initially_complete = len(facts) == len(row['supporting_facts'])
    trace = Trajectory(list(prefix), [0] * len(prefix))
    visible = tok.decode(prefix, skip_special_tokens=True)
    ledger = []
    for _ in range(cfg['max_searches'] - len(previous)):
        if len(facts) == len(row['supporting_facts']):
            break
        chosen = best_grounded_query(tok, row, visible, facts, retrieve, data['corpus'], cfg,
                                     previous + trace.queries)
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
        visible += '\n' + text
        evidence += '\n' + text
        facts = visible_facts(row, evidence)
        ledger.append({'query': query, 'new_fact_indices': sorted(gained), 'observation_ids': ids})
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
    return {'id': question_id, 'trajectory': trace.to_dict(), 'source_prefix_tokens': len(prefix),
            'source_episode_hash': fingerprint(episode), 'previous_queries': previous,
            'evidence_gains': ledger}, 'answer_repair' if initially_complete else 'search_continuation'

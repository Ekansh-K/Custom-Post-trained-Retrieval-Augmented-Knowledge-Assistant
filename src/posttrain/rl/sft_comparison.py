"""Frozen broad-replay schedules and independently checked teaching histories."""
from collections import Counter
from copy import deepcopy
import random

from posttrain.eval.metrics import exact_match, normalize_answer
from posttrain.generate.run import _render_prompt
from posttrain.rl.access import fingerprint
from posttrain.rl.corrections import audit_correction
from posttrain.rl.grounded import literal, visible_facts
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import observation, observation_ids, search_prompt

ARMS = ('ordinary', 'answer_repair', 'search_continuation')


def retain_native_reasoning(tok, source, correction):
    """Keep exact pre-answer model tokens as conditioning, never as labels."""
    turn = source['turns'][-1]
    text = turn['text']; tag = text.lower().find('<answer>')
    if tag < 0:
        return None
    ids = source['input_ids'][turn['start']:turn['end']]
    candidates = []
    for i in range(len(ids) + 1):
        prefix = tok.decode(ids[:i], skip_special_tokens=True)
        if len(prefix) <= tag and text.startswith(prefix):
            candidates.append((i, len(prefix)))
    offset, chars = max(candidates)
    # Do not cut through a word just to manufacture a changed teacher history.
    if (not text[:chars].strip() or text[chars:tag].strip()
            or correction['source_prefix_tokens'] != turn['start']):
        return None
    result = deepcopy(correction)
    trace = result['trajectory']; boundary = turn['start']
    reasoning = ids[:offset]
    trace['input_ids'][boundary:boundary] = reasoning
    trace['action_mask'][boundary:boundary] = [0] * len(reasoning)
    for action in trace['turns']:
        action['start'] += len(reasoning); action['end'] += len(reasoning)
    result.update(source_prefix_tokens=boundary + len(reasoning),
                  source_turn_start=boundary, native_reasoning_tokens=len(reasoning),
                  construction='native_pre_answer_continuation',
                  turn_boundary_correction=deepcopy(correction))
    return result


def training_plan(candidates, review, cfg):
    approved = {r['id'] for r in review['cases'] if r['decision'] == 'approve'}
    forbidden = set(review['quarantined']) | set(review['inherited_mechanism_holds'])
    ordinary = {r['id']: r['trajectory'] for r in candidates['broad_candidates']
                if r['id'] in approved and not r['mechanism_hold']}
    corrections = {r['id']: r for r in candidates['correction_candidates']
                   if r['id'] in ordinary and not r['mechanism_hold']}
    corrections = {i: r for i, r in corrections.items() if any(
        r['trajectory'][k] != ordinary[i][k] for k in ['input_ids', 'action_mask'])}
    if any(r.get('construction') != 'native_pre_answer_continuation' for r in corrections.values()):
        raise ValueError('This comparison requires native pre-answer continuations')
    if set(ordinary) != approved or approved & forbidden:
        raise ValueError('Unapproved or held training target')
    total, replacements = cfg['sft_steps'], cfg['correction_steps']
    if len(ordinary) > total or replacements < 1:
        raise ValueError('Schedule must cover the complete broad pool')
    rng = random.Random(cfg['seed'])
    schedule = sorted(ordinary); rng.shuffle(schedule)
    categories = {}
    for kind in ARMS[1:]:
        eligible = sorted(i for i, r in corrections.items() if r['category'] == kind)
        if len(eligible) < cfg['min_distinct_corrections']:
            raise ValueError('Insufficient distinct corrections: ' + kind)
        rng.shuffle(eligible); categories[kind] = eligible
        current = sum(i in eligible for i in schedule)
        for offset in range(max(0, replacements - current)):
            schedule.append(eligible[offset % len(eligible)])
    if len(schedule) > total:
        raise ValueError('Correction requirements exceed the frozen update budget')
    filler = sorted(ordinary); rng.shuffle(filler)
    schedule += [filler[i % len(filler)] for i in range(total - len(schedule))]
    rng.shuffle(schedule)
    selected = {}
    for kind, ids in categories.items():
        slots = sorted((j for j, i in enumerate(schedule) if i in ids),
                       key=lambda j: fingerprint(['sft-correction', cfg['seed'], kind, schedule[j], j]))
        chosen, seen = [], set()
        for j in slots:
            if schedule[j] not in seen:
                chosen.append(j); seen.add(schedule[j])
                if len(chosen) == replacements:
                    break
        chosen += [j for j in slots if j not in chosen][:replacements - len(chosen)]
        if len(chosen) != replacements or len({schedule[j] for j in chosen}) < cfg['min_distinct_corrections']:
            raise ValueError('Correction schedule repeats too few questions')
        selected[kind] = sorted(chosen)
    return {'ordinary': ordinary, 'corrections': corrections, 'schedule': schedule,
            'replacement_steps': selected, 'distinct_training_ids': len(set(schedule)),
            'question_occurrences': dict(Counter(schedule)),
            'unpaired_correction_ids': sorted(r['id'] for r in candidates['correction_candidates']
                if not r['mechanism_hold'] and r['id'] not in
                {b['id'] for b in candidates['broad_candidates']})}


def teaching_trace(plan, arm, step):
    identifier = plan['schedule'][step]
    changed = arm != 'ordinary' and step in plan['replacement_steps'][arm]
    return identifier, (plan['corrections'][identifier]['trajectory'] if changed
                        else plan['ordinary'][identifier]), changed


def joint_training_plan(parent, per_kind=8, seed=42):
    """Replace a fixed total of ordinary traces with both correction types.

    Select distinct question IDs within each category using training data only.
    Preserve the parent's complete question order and all ordinary teachers.
    """
    if per_kind < 1:
        raise ValueError('Joint correction count must be positive')
    chosen = {}
    for kind in ARMS[1:]:
        slots = sorted(parent['replacement_steps'][kind], key=lambda j: fingerprint(
            ['joint-correction', seed, kind, parent['schedule'][j], j]))
        selected, seen = [], set()
        for step in slots:
            identifier = parent['schedule'][step]
            if identifier not in seen:
                selected.append(step)
                seen.add(identifier)
            if len(selected) == per_kind:
                break
        if len(selected) != per_kind:
            raise ValueError('Insufficient distinct joint corrections: ' + kind)
        if any(parent['corrections'][parent['schedule'][j]]['category'] != kind for j in selected):
            raise ValueError('Joint correction category differs')
        chosen[kind] = sorted(selected)
    if set(chosen[ARMS[1]]) & set(chosen[ARMS[2]]):
        raise ValueError('Joint correction positions overlap')
    result = deepcopy(parent)
    result['replacement_steps']['joint'] = sorted(j for steps in chosen.values() for j in steps)
    result['joint_components'] = chosen
    result['joint_selection_seed'] = seed
    return result


def audit_ordinary(tok, truth, trace, initial, retrieve, cfg):
    prefix = tok.encode(_render_prompt(tok, tok, search_prompt(truth['question'], initial)),
                        add_special_tokens=False)
    if trace['input_ids'][:len(prefix)] != prefix:
        raise ValueError('Ordinary teaching prompt differs')
    mask = [0] * len(trace['input_ids']); cursor = len(prefix)
    evidence = observation(initial); public = truth['question'] + '\n' + evidence
    queries, titles = [], []
    for index, turn in enumerate(trace['turns']):
        start, end = turn['start'], turn['end']
        if start != cursor or not 0 < end - start <= cfg['max_new_tokens'] or end > len(mask):
            raise ValueError('Invalid teaching action span')
        mask[start:end] = [1] * (end - start)
        text = tok.decode(trace['input_ids'][start:end], skip_special_tokens=True)
        parsed = parse_model_turn(text)
        if parsed['kind'] != turn['kind'] or text != turn['text']:
            raise ValueError('Teaching action text differs')
        if parsed['kind'] == 'search':
            query = parsed['query']
            if (not literal(query, public) or query in queries
                    or normalize_answer(query) == normalize_answer(truth['answer'])):
                raise ValueError('Unavailable, repeated or answer-supplied teaching query')
            more = retrieve(query); ids = observation_ids(tok, more, cfg['max_observation_tokens'])
            if index + 1 == len(trace['turns']) or trace['input_ids'][end:trace['turns'][index+1]['start']] != ids:
                raise ValueError('Teaching observation differs')
            old = visible_facts(truth, evidence)
            observed = tok.decode(ids, skip_special_tokens=True)
            evidence += '\n' + observed; public += '\n' + observed
            if not visible_facts(truth, evidence) - old:
                raise ValueError('Teaching query adds no annotated evidence')
            queries.append(query); titles.extend(p['title'] for p in more)
            cursor = end + len(ids)
        elif parsed['kind'] == 'answer':
            if index != len(trace['turns'])-1 or not exact_match(parsed['answer'], truth['answer']):
                raise ValueError('Teaching answer differs')
            cursor = end
        else:
            raise ValueError('Malformed teaching action')
    if (mask != trace['action_mask'] or cursor != len(mask) or len(mask) > cfg['max_context']
            or queries != trace['queries'] or titles != trace['retrieved_titles']
            or len(queries) > cfg['max_searches'] or trace['final_answer'] != truth['answer']
            or trace['input_ids'][-1] != tok.eos_token_id
            or len(visible_facts(truth, evidence)) != len(truth['supporting_facts'])):
        raise ValueError('Teaching mask, answer, support or budget differs')


def audit_teachers(tok, data, cfg, env, plan):
    parent = data['training_parent']; truths = {r['id']: r for r in parent['train']}
    packs = {i: env.pack(truths[i]['question'], truths[i]['question'], 'prefix', initial=True)
             for i in plan['ordinary']}
    retrieve = lambda query: env.pack('', query, 'prefix')
    prepared = {**parent, 'diagnostic_parent': {'evidence_packs': packs}}
    source = {r['id']: r['trajectory'] for r in data['parent_episodes']}
    for identifier, trace in plan['ordinary'].items():
        audit_ordinary(tok, truths[identifier], trace, packs[identifier], retrieve, cfg)
    for identifier, item in plan['corrections'].items():
        original = item.get('turn_boundary_correction', item)
        audit_correction(tok, prepared, original, source[identifier], retrieve, cfg)
        if item.get('construction') == 'native_pre_answer_continuation':
            trace, old = item['trajectory'], original['trajectory']
            cut, boundary = item['source_prefix_tokens'], original['source_prefix_tokens']
            if (trace['input_ids'][:cut] != source[identifier]['input_ids'][:cut]
                    or any(trace['action_mask'][:cut])
                    or trace['input_ids'][cut:] != old['input_ids'][boundary:]
                    or trace['action_mask'][cut:] != old['action_mask'][boundary:]
                    or len(trace['input_ids']) > cfg['max_context']
                    or cut - boundary != item['native_reasoning_tokens']):
                raise ValueError('Native reasoning prefix or target mask differs')
            if retain_native_reasoning(tok, source[identifier], original) != item:
                raise ValueError('Pre-answer token boundary differs')
        public = truths[identifier]['question'] + '\n' + observation(packs[identifier])
        for obs in next(r['observations'] for r in data['parent_episodes'] if r['id'] == identifier):
            public += '\n' + tok.decode(obs['used_ids'], skip_special_tokens=True)
        for turn in item['trajectory']['turns']:
            if turn['kind'] == 'search':
                query = parse_model_turn(turn['text'])['query']
                if not literal(query, public):
                    raise ValueError('Correction query exists only in generated reasoning')
                public += '\n' + tok.decode(observation_ids(tok, retrieve(query), cfg['max_observation_tokens']),
                                           skip_special_tokens=True)
    env.verify_cache()
    return packs

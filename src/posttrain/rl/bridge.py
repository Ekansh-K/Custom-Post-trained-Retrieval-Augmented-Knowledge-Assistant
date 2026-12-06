"""Label-guided training curation of public two-query evidence bridges.

These are teacher-selected query paths, not autonomous model successes. Labels
verify gains and rank eligibility, never supply query strings or observations.
"""
from functools import lru_cache
import re,unicodedata

from posttrain.eval.metrics import normalize_answer
from posttrain.generate.run import _render_prompt
from posttrain.rl.access import fingerprint
from posttrain.rl.diagnose import oracle_pack
from posttrain.rl.grounded import literal, visible_facts
from posttrain.rl.trajectory import Trajectory, observation, observation_ids, search_prompt


def title_key(text):
    text=unicodedata.normalize('NFKC',text).casefold().replace("’", "'").replace("'", '')
    return ' '.join(re.findall(r'\w+',text))


@lru_cache(maxsize=2)
def title_keys(titles):
    return frozenset(title_key(t) for t in titles)


def public_titles(corpus, public, excluded, row, cfg, stage, *, allow_named_comparison=False):
    titles=tuple(p['title'] for p in corpus)
    candidates={t for t in titles if literal(t,public)}
    # Exact public spans may spell a known title with different punctuation.
    # Return the span itself, never an unseen canonical corpus-title string.
    keys=title_keys(titles);words=list(re.finditer(r"\w+(?:['’]\w+)*",public))
    for start in range(len(words)):
        for end in range(start,min(start+8,len(words))):
            query=public[words[start].start():words[end].end()]
            if title_key(query) in keys:candidates.add(query)
    candidates=[q for q in candidates if normalize_answer(q) not in excluded
                and (title_key(q)!=title_key(row['answer']) or
                     allow_named_comparison and row.get('type')=='comparison' and literal(q,row['question']))]
    return sorted(candidates,key=lambda q:fingerprint(['bridge-query',cfg['seed'],row['id'],stage,q]))


def advance(tok, row, evidence, query, retrieve, cfg):
    passages = retrieve(query)
    ids = observation_ids(tok, passages, cfg['max_observation_tokens'])
    decoded = tok.decode(ids, skip_special_tokens=True)
    return passages, ids, decoded, visible_facts(row, evidence + '\n' + decoded)


def build_path(tok, row, initial, retrieve, cfg, queries):
    if oracle_pack(row) is None or len(queries) != 2:
        raise ValueError('A bridge requires valid annotations and exactly two queries')
    evidence = observation(initial); public = row['question'] + '\n' + evidence
    facts = visible_facts(row, evidence)
    if len(facts) == len(row['supporting_facts']):
        raise ValueError('Initial support is already complete')
    if normalize_answer(row['answer']) in ['yes', 'no']:
        raise ValueError('Binary targets need separate mechanism review')
    prefix = tok.encode(_render_prompt(tok, tok, search_prompt(row['question'], initial)), add_special_tokens=False)
    trace = Trajectory(list(prefix), [0] * len(prefix)); ledger = []; one_hop = None
    initial_public = public; initial_facts = sorted(facts)
    if cfg.get('first_query_in_question') and not literal(queries[0],row['question']):
        raise ValueError('First bridge query must be a public question span')
    for index, query in enumerate(queries):
        if (not literal(query, public) or normalize_answer(query) in {normalize_answer(q) for q in queries[:index]}
                or normalize_answer(query) == normalize_answer(row['answer'])):
            raise ValueError('Unavailable, repeated or answer-supplied bridge query')
        if index and literal(title_key(query),title_key(initial_public)):
            raise ValueError('Second query was already available before the bridge')
        # Conservative mechanism proxy. Abbreviated aliases can still require
        # case review; this does not establish semantic answer unavailability.
        if literal(normalize_answer(row['answer']), normalize_answer(public)):
            raise ValueError('Literal reference answer already visible before query')
        more, ids, text, after = advance(tok, row, evidence, query, retrieve, cfg)
        gained = after - facts
        if not gained or (index == 0 and len(after) == len(row['supporting_facts'])):
            raise ValueError('Each bridge query must add facts and first must remain incomplete')
        if index and not literal(query, ledger[0]['observation_text']):
            raise ValueError('Second query must be disclosed by the first observation')
        action = '<search>' + query + '</search>'
        action_ids = tok.encode(action, add_special_tokens=False)
        if not 0 < len(action_ids) <= cfg['max_new_tokens']:
            raise ValueError('Bridge query exceeds action budget')
        start = len(trace.input_ids); trace.append(action_ids, action=True)
        trace.turns.append({'start': start, 'end': len(trace.input_ids), 'text': action,
                            'kind': 'search', 'stop_reason': 'supervised'})
        trace.queries.append(query); trace.retrieved_titles.extend(p['title'] for p in more)
        trace.append(ids, action=False)
        ledger.append({'query': query, 'titles': [p['title'] for p in more], 'observation_ids': ids,
                       'observation_text': text, 'new_fact_ids': sorted(gained), 'visible_fact_ids': sorted(after)})
        public += '\n' + text; evidence += '\n' + text; facts = after
        if index == 0: one_hop = list(trace.input_ids)
    if len(facts) != len(row['supporting_facts']) or len(trace.input_ids) + cfg['max_new_tokens'] > cfg['max_context']:
        raise ValueError('Incomplete final support or insufficient final action allowance')
    trace.stop_reason = 'teacher_prefix'
    return {'id': row['id'], 'trajectory': trace.to_dict(), 'one_hop_ids': one_hop,
            'initial_fact_ids': initial_facts, 'ledger': ledger,
            'label_guided_teacher_queries': True, 'gold_answer_injected': False}


def find_path(tok, row, initial, retrieve, corpus, cfg):
    if oracle_pack(row) is None: return None, {'reason': 'invalid_support_annotation'}
    if normalize_answer(row['answer']) in ['yes', 'no']: return None, {'reason': 'binary_target_hold'}
    evidence = observation(initial); public = row['question'] + '\n' + evidence
    facts = visible_facts(row, evidence)
    if len(facts) == len(row['supporting_facts']): return None, {'reason': 'initial_support_complete'}
    if literal(normalize_answer(row['answer']), normalize_answer(public)):
        return None, {'reason': 'literal_reference_already_visible'}
    first = public_titles(corpus, public, set(), row, cfg, 'first')
    if cfg.get('first_query_in_question'):first=[q for q in first if literal(q,row['question'])]
    probes = 0; failures = []
    for q1 in first[:cfg['first_query_candidates']]:
        _, ids, text, after = advance(tok, row, evidence, q1, retrieve, cfg); probes += 1
        if not after - facts or len(after) == len(row['supporting_facts']): continue
        second_public = public + '\n' + text
        second = [q for q in public_titles(corpus, second_public, {normalize_answer(q1)}, row, cfg, ['second', q1])
                  if not literal(title_key(q),title_key(public)) and literal(q,text)]
        for q2 in second[:cfg['second_query_candidates']]:
            probes += 1
            try: path = build_path(tok, row, initial, retrieve, cfg, [q1, q2])
            except ValueError as error:
                failures.append(str(error)); continue
            return path, {'reason': 'eligible_bridge', 'first_public_candidates': len(first),
                          'probes': probes, 'bounded_search': True}
    return None, {'reason': 'no_path_in_bounded_public_title_search', 'first_public_candidates': len(first),
                  'probes': probes, 'rejections': failures, 'not_proof_of_unreachability': True}


def collection_plan(tok, data, cfg, env):
    paths = []; census = []
    for row in data['train']:
        if row['id'] in data['curation_holds']:
            census.append({'id': row['id'], 'reason': 'inherited_curation_hold', 'note': data['curation_holds'][row['id']]}); continue
        initial = env.pack(row['question'], row['question'], 'prefix', initial=True)
        path, record = find_path(tok, row, initial, lambda q: env.pack('', q, 'prefix'), data['corpus'], cfg)
        census.append({'id': row['id'], **record})
        if path: paths.append(path)
    selected = sorted(paths, key=lambda p: fingerprint(['bridge-collection', cfg['seed'], p['id']]))[:cfg['collection_questions']]
    return {'census': census, 'eligible_paths': paths, 'selected_paths': selected,
            'label_guided_training_curation': True, 'optimizer_updates': 0, 'development_questions': 0}


def reader_plan(tok, path, truth, initial, corpus, cfg):
    from posttrain.rl.diagnose import crop_passages, distractors, matched_observation
    trace = path['trajectory']; last = trace['turns'][-1]
    forbidden = {p['title'] for p in truth['paragraphs']} | {p['title'] for p in initial}
    forbidden |= {title for entry in path['ledger'] for title in entry['titles']}
    controls = crop_passages(tok, distractors(corpus, truth['id'], 'bridge-second:' + trace['queries'][-1], forbidden, cfg['k']), cfg['passage_tokens'])
    matched = matched_observation(tok, controls, path['ledger'][-1]['observation_ids'])
    inputs = {'one_hop': path['one_hop_ids'], 'two_hop': trace['input_ids'],
              'second_distractor': trace['input_ids'][:last['end']] + matched}
    cap = min(cfg['max_new_tokens'], *(cfg['max_context'] - len(v) for v in inputs.values()))
    if cap != cfg['max_new_tokens']: raise ValueError('Reader probes cannot fit the full shared action allowance')
    return {'id': truth['id'], 'input_ids': inputs, 'eligible': True, 'shared_action_cap': cap,
            'distractor_titles': [p['title'] for p in controls], 'distractor_observation_ids': matched,
            'control_new_fact_ids': sorted(visible_facts(truth, tok.decode(matched, skip_special_tokens=True)) - set(path['ledger'][0]['visible_fact_ids'])),
            'production_instruction_unchanged': True, 'extra_retrieval_calls': 0}


def sample_specs(paths, cfg):
    return [{'id': p['id'], 'seeds': [int(fingerprint(['bridge-natural', cfg['seed'], p['id'], i])[:8], 16) % (2**31)
                                     for i in range(cfg['num_generations'])]} for p in paths]

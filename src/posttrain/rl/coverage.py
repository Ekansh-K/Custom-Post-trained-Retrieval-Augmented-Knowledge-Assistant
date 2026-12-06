"""Attribute missing literal support in an already verified Hotpot run."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

from posttrain.eval.metrics import exact_match, normalize_answer, token_f1
from posttrain.rl.diagnose import crop_passages, oracle_pack
from posttrain.rl.grounded import literal
from posttrain.rl.repair import fingerprint, write_json
from posttrain.rl.trajectory import observation, observation_ids


def fact_gaps(tok, row, initial, observations, corpus, passage_tokens):
    """Exclusive attribution of each fact, not a claim about inferred evidence."""
    if oracle_pack(row) is None:
        return None
    norm = normalize_answer
    before = norm(observation(initial))
    after = norm(observation(initial) + '\n'.join(tok.decode(o['used_ids'], skip_special_tokens=True)
                                                for o in observations))
    retrieved = {t for o in observations for t in o['real_titles']}
    initial_titles = {p['title'] for p in initial}
    paragraphs = {p['title']: p for p in row['paragraphs']}
    facts = []
    for f in row['supporting_facts']:
        title = f['title']
        text = paragraphs[title]['sentences'][f['sent_id']]
        sentence = norm(text)
        if not sentence:
            return None
        if sentence in before:
            cause = 'initially_visible'
        elif sentence in after:
            cause = 'added_by_search'
        elif title not in corpus or sentence not in norm(corpus[title]['text']):
            cause = 'corpus_mismatch'
        elif title not in retrieved:
            cause = 'support_doc_not_retrieved'
        elif sentence not in norm(observation(crop_passages(tok, [corpus[title]], passage_tokens))):
            cause = 'passage_prefix_crop'
        else:
            cause = 'observation_crop'
        if sentence in before:
            initial_cause = 'visible'
        elif title not in corpus or sentence not in norm(corpus[title]['text']):
            initial_cause = 'corpus_mismatch'
        elif title not in initial_titles:
            initial_cause = 'doc_not_retrieved'
        else:
            initial_cause = 'passage_prefix_crop'
        facts.append({**f, 'sentence': text, 'cause': cause, 'initial_cause': initial_cause})
    return facts


def analyze(directory):
    """Require accepted provenance, then independently score and replay evidence."""
    from transformers import AutoTokenizer
    from posttrain.retrieve.bm25 import Bm25Index

    run = Path(directory)
    root = run / 'outputs/hotpot-results'
    read = lambda p: json.loads(p.read_text())
    data, manifest = read(root / 'data.json'), read(root / 'manifest.json')
    verified, inputs, submission = [read(run / name) for name in
                                   ['verified-review.json', 'input_record.json', 'submission.json']]
    frozen = {n.targets[0].id: ast.literal_eval(n.value)
        for n in ast.parse((run / 'build/hotpot.py').read_text()).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {'CONFIG', 'SOURCES', 'EXCLUDED_IDS'}}
    cfg = manifest['config']
    if cfg != frozen['CONFIG'] or fingerprint(data) != inputs['sha256']:
        raise ValueError('Manifest or canonical input changed')
    for name, content in frozen['SOURCES'].items():
        if (run / 'outputs/hotpot-code' / name).read_text() != content:
            raise ValueError('Accepted source changed: ' + name)
    digest = fingerprint({'sources': frozen['SOURCES'],
        'config': {k: v for k, v in cfg.items() if k != 'source_hash'},
        'excluded_ids': sorted(frozen['EXCLUDED_IDS']), 'prepared_data': data, 'dataset_source': inputs['dataset']})
    if not digest == cfg['source_hash'] == submission['source_hash'] == verified['source_hash']:
        raise ValueError('Source provenance differs')
    dev = {r['id']: r for r in data['dev']}
    forbidden = set(data['reserved_audit_ids']) | set(data['excluded_ids']) | {r['id'] for r in data['train']}
    if set(dev) & forbidden:
        raise ValueError('Development split overlaps a reserved or training split')
    control, decision = [read(root / (name + '_after.json')) for name in ['token_mean', 'decision']]
    for rows in [control, decision]:
        if len(rows) != len(dev) or {r['id'] for r in rows} != set(dev):
            raise ValueError('Evaluation IDs differ')
        for r in rows:
            if r['gold'] != dev[r['id']]['answer'] or r['em'] != exact_match(r['prediction'], r['gold']) or r['f1'] != token_f1(r['prediction'], r['gold']):
                raise ValueError('Saved score differs from raw answer')
    tok = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    corpus = {p['title']: p for p in data['corpus']}
    index = Bm25Index(data['corpus'])
    controls = {r['id']: r for r in control}
    counts, initial_counts, missing, regressions, searches, per_question = Counter(), Counter(), [], [], [], []
    for e in decision:
        row = dev[e['id']]
        initial = data['diagnostic_parent']['evidence_packs'][row['id']]
        facts = fact_gaps(tok, row, initial, e['observations'], corpus, cfg['passage_tokens'])
        complete = facts is not None and all(f['cause'] in ['initially_visible', 'added_by_search'] for f in facts)
        if complete != e['all_support_visible']:
            raise ValueError('Literal support replay differs')
        if facts is not None:
            initial_counts.update(f['initial_cause'] for f in facts)
        prior = row['question'] + '\n' + observation(initial)
        seen = {p['title'] for p in initial}
        ranked_queries = []
        turns = e['trajectory']['turns']
        if len(e['observations']) != len(e['trajectory']['queries']):
            raise ValueError('Query/observation counts differ')
        for i, obs in enumerate(e['observations']):
            passages = crop_passages(tok, [corpus[t] for t in obs['real_titles']], cfg['passage_tokens'])
            ids = observation_ids(tok, passages, cfg['max_observation_tokens'])
            if ids != obs['real_ids'] or ids != obs['used_ids'] or obs['real_titles'] != obs['used_titles']:
                raise ValueError('Natural observation differs from frozen corpus')
            if e['trajectory']['input_ids'][turns[i]['end']:turns[i + 1]['start']] != ids or any(e['trajectory']['action_mask'][turns[i]['end']:turns[i + 1]['start']]):
                raise ValueError('Observation history or mask differs')
            if obs['query'] != e['trajectory']['queries'][i]:
                raise ValueError('Observation query differs')
            ranked = index.search(obs['query'], 20)
            ranked_queries.append(ranked)
            searches.append({'id': row['id'], 'query': obs['query'],
                'literal_in_prior': literal(obs['query'], prior),
                'query_matches_seen_title': any(normalize_answer(obs['query']) == normalize_answer(t) for t in seen),
                'new_documents': len(set(obs['real_titles']) - seen),
                'recorded_top3': obs['real_titles'], 'local_top20': ranked,
                'local_top3_matches_recorded': [t for t, s in ranked[:cfg['k']]] == obs['real_titles']})
            seen.update(obs['real_titles'])
            prior += '\n' + tok.decode(ids, skip_special_tokens=True)
        if e['observations'] and facts is not None:
            counts.update(f['cause'] for f in facts)
            for f in facts:
                if f['cause'] in ['initially_visible', 'added_by_search']:
                    continue
                ranks = [i + 1 for ranked in ranked_queries for i, (t, s) in enumerate(ranked) if t == f['title']]
                missing.append({'id': row['id'], **f, 'best_local_rank20': min(ranks) if ranks else None,
                    'full_title_literal_in_prior': literal(f['title'], prior),
                    'full_title_literal_in_question': literal(f['title'], row['question'])})
        if controls[row['id']]['em'] and not e['em']:
            regressions.append({'id': row['id'], 'question': row['question'], 'gold': row['answer'],
                'control': controls[row['id']]['prediction'], 'decision': e['prediction'],
                'searched': bool(e['observations']), 'complete_support': complete,
                'gold_literal_in_initial': normalize_answer(row['answer']) in normalize_answer(observation(initial)),
                'initial': initial, 'facts': facts})
        per_question.append({'id': row['id'], 'searched': bool(e['observations']),
            'correct': e['em'], 'control_correct': controls[row['id']]['em'],
            'complete_support': complete, 'facts': facts})
    not_retrieved = [f for f in missing if f['cause'] == 'support_doc_not_retrieved']
    train_turns = Counter(t['kind'] for id in read(root / 'schedule.json')
        for p in data['grounded_ablation']['pairs'] if p['id'] == id for t in p['grounded']['turns'][1:])
    summary = {'searched_questions': sum(bool(r['trajectory']['queries']) for r in decision),
        'search_calls': len(searches), 'second_search_calls': sum(max(0, len(r['trajectory']['queries']) - 1) for r in decision),
        'searched_support_fact_causes': dict(counts), 'missing_support_facts': len(missing),
        'initial_support_fact_causes_all_valid_dev': dict(initial_counts),
        'unretrieved_support_facts_at_local_rank4_to20': sum(f['best_local_rank20'] is not None and f['best_local_rank20'] >= 4 for f in not_retrieved),
        'unretrieved_support_facts_with_literal_full_title_in_prior': sum(f['full_title_literal_in_prior'] for f in not_retrieved),
        'queries_matching_already_seen_title': sum(s['query_matches_seen_title'] for s in searches),
        'queries_returning_no_new_documents': sum(s['new_documents'] == 0 for s in searches),
        'local_top3_replays_differing': sum(not s['local_top3_matches_recorded'] for s in searches),
        'answer_regressions': len(regressions), 'answer_regressions_with_complete_support': sum(r['complete_support'] for r in regressions),
        'scheduled_teacher_actions_after_first': dict(train_turns)}
    return {'source_hash': digest, 'input_sha256': inputs['sha256'], 'summary': summary,
        'interpretation': 'Literal support is a proxy. Local top20 ranks are diagnostics, not deployed retrieval or an EM gain. No reserved questions scored or optimizer updates performed.',
        'file_hashes': {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in ['data.json', 'manifest.json', 'token_mean_after.json', 'decision_after.json']},
        'regressions': regressions, 'missing': missing, 'searches': searches, 'questions': per_question}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', help='Verified decision-weighting run directory')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = analyze(args.directory)
    write_json(Path(args.out), result)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()

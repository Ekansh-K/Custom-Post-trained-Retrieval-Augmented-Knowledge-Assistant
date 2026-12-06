#!/usr/bin/env python3
"""Reconstruct answer changes from a verified frozen document-selection run."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inspect(run):
    read = lambda path: json.loads(path.read_text())
    root = run / 'outputs/hotpot-results'
    frozen = {n.targets[0].id: ast.literal_eval(n.value)
              for n in ast.parse((run / 'build/hotpot.py').read_text()).body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in {'SOURCES', 'CONFIG', 'EXCLUDED_IDS'}}
    data, manifest = read(root / 'data.json'), read(root / 'manifest.json')
    submission, inputs, verified = (read(run / name) for name in
                                   ['submission.json', 'input_record.json', 'verified-review.json'])
    cfg = {k: v for k, v in frozen['CONFIG'].items() if k != 'source_hash'}
    source_hash = digest({'sources': frozen['SOURCES'], 'config': cfg,
                         'excluded_ids': sorted(frozen['EXCLUDED_IDS']),
                         'prepared_data': data, 'dataset_source': inputs['dataset']})
    assert source_hash == submission['source_hash'] == verified['source_hash']
    assert digest(data) == inputs['sha256']
    assert manifest['config'] == frozen['CONFIG']
    assert verified['fresh_base_reload_exact'] and verified['training_updates'] == 0
    for name, text in frozen['SOURCES'].items():
        assert (run / 'outputs/hotpot-code' / name).read_text() == text, name
    sys.path.insert(0, str(run / 'outputs/hotpot-code/src'))
    from transformers import AutoTokenizer
    from posttrain.eval.metrics import normalize_answer, exact_match
    from posttrain.rl.evidence import EvidenceEnvironment
    from posttrain.rl.trajectory import observation

    tok = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    truth = {r['id']: r for r in data['dev']}
    plan = {p['id']: p for p in read(root / 'packing_plan.json')}
    selection = {(r['question'], r['query']): r for r in read(root / 'selection_records.json').values()}
    env = EvidenceEnvironment(data['corpus'], tok, cfg, read(root / 'query_cache.json'))
    baseline, candidate = (read(root / (a + '.json')) for a in ['prefix', 'all_documents'])
    assert [r['id'] for r in baseline] == [r['id'] for r in candidate] == list(truth)
    cases = []
    for left, right in zip(baseline, candidate):
        assert left['em'] == exact_match(left['prediction'], truth[left['id']]['answer'])
        assert right['em'] == exact_match(right['prediction'], truth[right['id']]['answer'])
        if left['em'] == right['em']:
            continue
        q = truth[left['id']]
        case = {'id': q['id'], 'question': q['question'], 'gold': q['answer'],
                'direction': 'gained' if right['em'] else 'lost', 'arms': {},
                'source_support_paragraphs': [p for p in q['paragraphs'] if p['title'] in q['gold_titles']]}
        for arm, row in [('prefix', left), ('all_documents', right)]:
            initial = plan[q['id']]['arms'][arm]['passages']
            ep = row['trajectory']
            assert ep['input_ids'][:ep['turns'][0]['start']] == plan[q['id']]['arms'][arm]['prompt_ids']
            stages = [{'kind': 'initial', 'titles': [p['title'] for p in initial],
                       'text': observation(initial), 'passages': initial}]
            for obs in row['observations']:
                packed, _ = env.pack_arm(q['question'], obs['query'], arm)
                stages.append({'kind': 'search', 'query': obs['query'], 'titles': obs['real_titles'],
                               'text': tok.decode(obs['used_ids'], skip_special_tokens=True),
                               'before_observation_cap': observation(packed),
                               'tokens': len(obs['used_ids'])})
            facts = []
            for f in q['supporting_facts']:
                paragraph = next(p for p in q['paragraphs'] if p['title'] == f['title'])
                sentence = paragraph['sentences'][f['sent_id']]
                norm = normalize_answer(sentence)
                visible = [i for i, s in enumerate(stages) if norm and norm in normalize_answer(s['text'])]
                selected = any(f['title'] in s['titles'] for s in stages)
                prefix = observation([p for p in initial if p['title'] == f['title']])
                prefix += '\n'.join(s.get('before_observation_cap', '') for s in stages[1:]
                                    if f['title'] in s['titles'])
                reason = ('visible' if visible else 'document_not_received' if not selected else
                          'observation_cap' if norm and norm in normalize_answer(prefix) else 'body_prefix')
                facts.append({**f, 'sentence': sentence,
                              'visible_stages': visible, 'visibility_reason': reason})
            assert all(bool(f['visible_stages']) for f in facts) == row['all_support_visible']
            # Sentence presence is a literal diagnostic. It is not a proof that a
            # complete reasoning chain or a negated answer is established.
            visible_sentences = []
            for p in q['paragraphs']:
                for i, sentence in enumerate(p['sentences']):
                    norm = normalize_answer(sentence)
                    seen = [j for j, s in enumerate(stages) if norm and norm in normalize_answer(s['text'])]
                    if seen:
                        visible_sentences.append({'title': p['title'], 'sent_id': i,
                                                  'sentence': sentence, 'stages': seen})
            case['arms'][arm] = {'prediction': row['prediction'], 'em': row['em'],
                                 'queries': ep['queries'], 'actions': ep['turns'],
                                 'complete_support': row['all_support_visible'],
                                 'stages': stages, 'annotated_facts': facts,
                                 'visible_context_sentences': visible_sentences,
                                 'selection': selection[(q['question'], q['question'])]}
        case['initial_titles_removed'] = sorted(set(case['arms']['prefix']['stages'][0]['titles']) -
                                                set(case['arms']['all_documents']['stages'][0]['titles']))
        case['initial_titles_added'] = sorted(set(case['arms']['all_documents']['stages'][0]['titles']) -
                                              set(case['arms']['prefix']['stages'][0]['titles']))
        case['annotation_complete_transition'] = [left['all_support_visible'], right['all_support_visible']]
        a, b = case['arms']['prefix'], case['arms']['all_documents']
        case['initial_membership_same'] = (set(a['stages'][0]['titles']) == set(b['stages'][0]['titles']))
        case['identical_initial_document_bodies'] = (
            {p['title']: p['text'] for p in a['stages'][0]['passages']} ==
            {p['title']: p['text'] for p in b['stages'][0]['passages']})
        case['search_observations_identical'] = ([o['used_ids'] for o in left['observations']] ==
                                                [o['used_ids'] for o in right['observations']])
        cases.append(case)
    counts = dict(Counter(c['direction'] for c in cases))
    expected = verified['contrasts']['all_documents_minus_prefix']
    assert {c['id'] for c in cases if c['direction'] == 'gained'} == set(expected['gained_ids'])
    assert {c['id'] for c in cases if c['direction'] == 'lost'} == set(expected['lost_ids'])
    files = ['data.json', 'packing_plan.json', 'prefix.json', 'all_documents.json', 'selection_records.json']
    return {'source_hash': source_hash, 'input_sha256': inputs['sha256'],
            'premise': 'More lexical coverage preserves answer-bearing evidence and improves answer selection.',
            'method': 'Offline reconstruction of audited trajectories; no new model inference or scoring changes.',
            'raw_file_sha256': {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files},
            'counts': counts, 'cases': cases}


def readable(result):
    lines = []
    for case in result['cases']:
        lines.extend([f"{case['direction'].upper()} {case['id']}", case['question'], f"Gold: {case['gold']}"])
        for arm, item in case['arms'].items():
            lines.append(f"{arm}: {item['prediction']} | queries={item['queries']} | complete={item['complete_support']}")
            for stage in item['stages']:
                lines.extend([f"  {stage['kind']} {stage.get('query', '')}", stage['text']])
            lines.append('  Annotated support:')
            lines.extend(f"    visible={f['visible_stages']} {f['title']}#{f['sent_id']}: {f['sentence']}" for f in item['annotated_facts'])
        lines.append('')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--annotations', type=Path, help='Reviewed observations, kept separate from computed facts')
    parser.add_argument('--report', type=Path, help='Save the compact reviewed case diagnosis')
    args = parser.parse_args()
    result = inspect(args.run)
    (args.run / 'case-evidence.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.run / 'case-evidence.txt').write_text(readable(result) + '\n')
    if args.annotations:
        annotations = json.loads(args.annotations.read_text())
        assert set(annotations) == {c['id'] for c in result['cases']}
        report_cases = []
        for case in result['cases']:
            note = annotations[case['id']]
            assert note['direction'] == case['direction']
            for check in note['checks']:
                if check['location'] == 'source':
                    texts = [p['text'] for p in case['source_support_paragraphs'] if p['title'] == check['title']]
                else:
                    texts = [s['text'] for s in case['arms'][check['arm']]['stages']]
                seen = any(check['text'] in text for text in texts)
                assert seen == check.get('present', True), (case['id'], check)
            report_cases.append({k: case[k] for k in ['id', 'question', 'gold', 'direction',
                'initial_titles_removed', 'initial_titles_added', 'annotation_complete_transition',
                'initial_membership_same', 'identical_initial_document_bodies', 'search_observations_identical']} |
                {'predictions': {a: r['prediction'] for a, r in case['arms'].items()},
                 'queries': {a: r['queries'] for a, r in case['arms'].items()}, 'review': note})
        report = {k: result[k] for k in ['source_hash', 'input_sha256', 'premise', 'method', 'raw_file_sha256', 'counts']}
        report.update(annotation_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                      diagnosis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      evidence_file=str((args.run / 'case-evidence.json').resolve()),
                      tag_counts=dict(Counter(t for c in report_cases for t in c['review']['tags'])),
                      cases=report_cases,
                      limitations='Post-hoc descriptive case review. Tags overlap and do not identify independent causal effects. No new inference, training, prompt changes or EM changes. Cases must not become development-label training examples.')
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'source_hash': result['source_hash'], 'counts': result['counts'],
                      'output': str(args.run / 'case-evidence.json')}, indent=2))

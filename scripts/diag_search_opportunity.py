#!/usr/bin/env python3
"""Measure training-only retrieval opportunity; oracle queries are diagnostics."""
import argparse
import json
import os
from pathlib import Path

from posttrain.eval.metrics import title_recall
from posttrain.rl.repair import make_environment
from posttrain.rl.trajectory import supervised_search_trace


def teacher_query_diagnostics(tokenizer, traces, training_rows):
    from posttrain.eval.metrics import normalize_answer

    rows = {r['id']: r for r in training_rows}
    queries = []
    for item in traces:
        if item['id'] not in rows:
            raise ValueError('Teacher query audit accepts training traces only')
        ep = item['trajectory']
        index = 0
        for turn in ep['turns']:
            if turn['kind'] != 'search':
                continue
            query = ep['queries'][index]
            index += 1
            prior = normalize_answer(tokenizer.decode(ep['input_ids'][:turn['start']], skip_special_tokens=True))
            queries.append({'id': item['id'], 'query': query,
                'query_literal_in_prior_context': normalize_answer(query) in prior,
                'query_equals_gold_answer': normalize_answer(query) == normalize_answer(rows[item['id']]['answer'])})
        if index != len(ep['queries']):
            raise ValueError('Teacher query history differs from its turn list')
    return {'search_queries': len(queries),
        'query_literal_in_prior_context': sum(q['query_literal_in_prior_context'] for q in queries),
        'query_not_literal_in_prior_context': sum(not q['query_literal_in_prior_context'] for q in queries),
        'query_equals_gold_answer': sum(q['query_equals_gold_answer'] for q in queries),
        'interpretation': 'Literal availability is a proxy. Absent titles may still be inferable; matching an answer is not proof of leakage.',
        'rows': queries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', default='configs/hotpot_repair.json')
    parser.add_argument('--profile', default='smoke')
    parser.add_argument('--teacher-traces', help='Retained, verified training demonstrations for a query-availability audit')
    parser.add_argument('--out', default='scratch/hotpot-repair/search-opportunity.json')
    parser.add_argument('--cache-dir', default='/data/TA_Project/cache/huggingface')
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', args.cache_dir)
    from transformers import AutoTokenizer

    cfg = json.loads(Path(args.config).read_text())
    if args.profile != 'smoke':
        cfg = {**cfg, **cfg['profiles'][args.profile]}
    data = json.loads(Path(args.data).read_text())
    tok = AutoTokenizer.from_pretrained(cfg['model_id'], revision=cfg['model_revision'])
    retrieve, packs = make_environment(data, cfg, tok)
    rows = []
    for row in data['train']:
        initial = [p['title'] for p in packs[row['id']]]
        gold = list(dict.fromkeys(row['gold_titles']))
        # Queries copied from gold labels deliberately measure opportunity only.
        # They are never used to select training groups or compute policy rewards.
        oracle = list(initial)
        for title in [t for t in gold if t not in initial][:cfg['max_searches']]:
            oracle.extend(p['title'] for p in retrieve(title))
        first = title_recall(initial, gold, len(initial))
        after = title_recall(oracle, gold, len(oracle))
        rows.append({'id': row['id'], 'first_title_recall': first,
                     'oracle_query_title_recall': after})
    n = len(rows)
    traces = [supervised_search_trace(tok, row, packs[row['id']], retrieve, cfg) for row in data['train']]
    traces = [t for t in traces if t is not None]
    result = {'n_train': n, 'data_hash': data['data_hash'],
        'n_dev': len(data['dev']), 'reserved_audit': len(data.get('reserved_audit_ids', [])),
        'corpus': len(data['corpus']), 'verified_demos': len(traces),
        'demos_with_search': sum(bool(t.queries) for t in traces),
        'max_demo_tokens': max((len(t.input_ids) for t in traces), default=0),
        'first_title_recall': sum(r['first_title_recall'] for r in rows) / n,
        'oracle_query_title_recall': sum(r['oracle_query_title_recall'] for r in rows) / n,
        'questions_with_retrieval_gain': sum(r['oracle_query_title_recall'] > r['first_title_recall'] for r in rows),
        'deployable_method': False, 'generator_evaluated': False, 'rows': rows}
    if args.teacher_traces:
        result['teacher_queries'] = teacher_query_diagnostics(tok,
            json.loads(Path(args.teacher_traces).read_text()), data['train'])
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    summary = {k: v for k, v in result.items() if k != 'rows'}
    if 'teacher_queries' in summary:
        summary['teacher_queries'] = {k: v for k, v in summary['teacher_queries'].items() if k != 'rows'}
    print(json.dumps(summary))


if __name__ == '__main__':
    main()

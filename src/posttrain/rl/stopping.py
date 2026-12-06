"""Frozen, training-only recovery branches with a matched extra-action control."""
from collections import defaultdict
import math
import random

from posttrain.eval.metrics import exact_match, normalize_answer, token_f1
from posttrain.rl.access import fingerprint
from posttrain.rl.search_format import parse_model_turn


FEEDBACK = '\n<information>\nNo new documents were returned for this search request.\n</information>\n'
ANSWER_NOW = ('Give your best concise final answer using only the evidence already available. '
              'Do not request another search. Finish with <answer>short answer</answer>.\n')


def first_trigger(source, max_searches):
    """Detect the first repeated or over-budget request using public actions only."""
    seen = set()
    executed = 0
    for index, turn in enumerate(source['trajectory']['turns']):
        parsed = parse_model_turn(turn['text'])
        if parsed['kind'] != 'search':
            continue
        query = normalize_answer(parsed['query'])
        reasons = []
        if query in seen:
            reasons.append('repeated_query')
        if executed >= max_searches:
            reasons.append('search_budget_exhausted')
        if reasons:
            return {'turn_index': index, 'prefix_end': turn['end'],
                    'query': parsed['query'], 'previous_searches': executed, 'reasons': reasons}
        seen.add(query)
        executed += 1
    return None


def recovery_plan(tok, source, cfg, source_key):
    trigger = first_trigger(source, cfg['max_searches'])
    if trigger is None:
        return None
    prefix = source['trajectory']['input_ids'][:trigger['prefix_end']]
    feedback = tok.encode(FEEDBACK, add_special_tokens=False)
    instruction = tok.encode(ANSWER_NOW, add_special_tokens=False)
    inputs = {'neutral': prefix + feedback, 'answer_now': prefix + feedback + instruction}
    cap = min(cfg['max_new_tokens'], *(cfg['max_context'] - len(ids) for ids in inputs.values()))
    seed = int(fingerprint(['stopping-recovery', cfg['seed'], source_key, trigger['turn_index']])[:8], 16) % (2**31)
    return {'source_key': source_key, 'id': source['id'], 'trigger': trigger,
            'source_prefix_hash': fingerprint(prefix), 'input_ids': inputs,
            'shared_action_cap': max(0, cap), 'eligible': cap > 0,
            'sample': source['sampling']['sample'], 'branch_seed': seed,
            'extra_actions_per_branch': 1, 'extra_retrieval_calls': 0}


def make_branch(plan, arm, generated, text, reason, truth):
    parsed = parse_model_turn(text)
    answered = parsed['kind'] == 'answer' and reason != 'length'
    prediction = parsed['answer'] if answered else ''
    if reason == 'length':
        stop = 'completion_limit'
    elif parsed['kind'] == 'search':
        stop = 'search_requested'
    else:
        stop = parsed['kind']
    prefix = plan['input_ids'][arm]
    return {'arm': arm, 'input_ids': prefix + generated,
            'continuation_mask': [0] * len(prefix) + [1] * len(generated),
            'generated_ids': generated, 'text': text, 'generation_stop': reason,
            'stop_reason': stop, 'prediction': prediction,
            'em': exact_match(prediction, truth['answer']), 'f1': token_f1(prediction, truth['answer'])}


def audit_branch(tok, row, plan, arm, truth, *, eos_token_ids=None):
    ids = row['generated_ids']
    if not plan['eligible'] or not 0 < len(ids) <= plan['shared_action_cap']:
        raise ValueError('Recovery continuation exceeds its matched budget')
    text = tok.decode(ids, skip_special_tokens=True)
    if row['generation_stop'] not in ['tag', 'eos', 'length']:
        raise ValueError('Unknown recovery generation stop')
    eos = tok.eos_token_id if eos_token_ids is None else eos_token_ids
    eos_ids = eos if isinstance(eos, list) else [eos]
    if row['generation_stop'] == 'length' and len(ids) != plan['shared_action_cap']:
        raise ValueError('Recovery length stop before its allowance')
    if row['generation_stop'] == 'eos' and ids[-1] not in eos_ids:
        raise ValueError('Recovery EOS stop differs')
    if row['generation_stop'] == 'tag' and '</search>' not in text.lower() and '</answer>' not in text.lower():
        raise ValueError('Recovery tag stop differs')
    if row != make_branch(plan, arm, ids, text, row['generation_stop'], truth):
        raise ValueError('Recovery history, mask, text or raw score differs')


def clustered_contrast(records, left, right, n_boot=2000):
    """Bootstrap question means, preserving dependence between four samples."""
    per_question = defaultdict(list)
    for record in records:
        delta = record[right] - record[left]
        if not math.isfinite(delta):
            raise ValueError('Nonfinite recovery contrast')
        per_question[record['id']].append(delta)
    if not per_question:
        return None
    values = [sum(per_question[i]) / len(per_question[i]) for i in sorted(per_question)]
    rng = random.Random(0)
    boot = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(n_boot))
    return {'questions': len(values), 'trajectories': len(records), 'delta_question_mean': sum(values) / len(values),
            'ci95_lo': boot[int(.025 * n_boot)], 'ci95_hi': boot[min(n_boot - 1, int(.975 * n_boot))],
            'trajectory_gains': sum(r[right] > r[left] for r in records),
            'trajectory_losses': sum(r[right] < r[left] for r in records),
            'method': 'Question-cluster bootstrap of within-question trajectory means; descriptive, training-only.'}

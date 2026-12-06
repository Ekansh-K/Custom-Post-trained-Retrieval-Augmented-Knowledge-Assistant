"""Matched question schedules for broad replay versus native-prefix continuation."""
from collections import Counter
import random


def matched_plan(replay,pairs,approved_ids,seed,steps=128,continuation_slots=16):
    """Keep every broad question and place each distinct paired case once.

    The resulting keys match the existing SFT teaching_trace/train functions.
    Only the continuation arm replaces the designated ordinary teachers.
    """
    by_id={p['id']:p for p in pairs};ids=sorted(by_id)
    if (len(ids)!=len(pairs) or len(ids)!=continuation_slots or set(ids)-set(approved_ids)
            or set(ids)&set(replay) or steps-continuation_slots<len(replay)):
        raise ValueError('Require distinct approved pairs, disjoint replay and enough coverage slots')
    rng=random.Random(seed);broad=sorted(replay);rng.shuffle(broad)
    filler=sorted(replay);rng.shuffle(filler)
    broad += [filler[i%len(filler)] for i in range(steps-continuation_slots-len(broad))]
    schedule=broad+ids;rng.shuffle(schedule)
    ordinary={**replay,**{i:by_id[i]['ordinary']['trajectory'] for i in ids}}
    corrections={i:by_id[i]['continuation'] for i in ids}
    slots=[i for i,identifier in enumerate(schedule) if identifier in by_id]
    if len(slots)!=continuation_slots or any(schedule.count(i)!=1 for i in ids):raise ValueError('Paired questions were repeated or omitted')
    return {'ordinary':ordinary,'corrections':corrections,'schedule':schedule,
      'replacement_steps':{'search_continuation':slots},'selected_pair_ids':ids,
      'distinct_training_ids':len(set(schedule)),'question_occurrences':dict(Counter(schedule)),
      'seed':seed,'steps':steps,'continuation_slots':continuation_slots,
      'compute_matched':False,'question_schedule_matched':True}

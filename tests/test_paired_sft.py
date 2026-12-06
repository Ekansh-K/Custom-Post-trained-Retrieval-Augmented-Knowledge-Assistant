import pytest
from posttrain.rl.paired_sft import matched_plan
from posttrain.rl.sft_comparison import teaching_trace


def test_common_question_order_full_replay_coverage_and_distinct_replacement_cases():
    replay={str(i):{'input_ids':[i],'action_mask':[1]} for i in range(101)}
    pairs=[{'id':'p'+str(i),'ordinary':{'trajectory':{'input_ids':[i,1],'action_mask':[1,1]}},
            'continuation':{'trajectory':{'input_ids':[i,2],'action_mask':[0,1]}}} for i in range(16)]
    approved={p['id'] for p in pairs};plan=matched_plan(replay,pairs,approved,42)
    assert len(plan['schedule'])==128 and len(set(plan['schedule']))==117
    assert set(replay)<=set(plan['schedule']) and all(plan['schedule'].count(i)==1 for i in approved)
    assert len(plan['replacement_steps']['search_continuation'])==16
    changes=0
    for step in range(128):
        a,ordinary,changed_a=teaching_trace(plan,'ordinary',step)
        b,continuation,changed_b=teaching_trace(plan,'search_continuation',step)
        assert a==b and not changed_a
        assert (ordinary!=continuation)==changed_b;changes+=changed_b
    assert changes==16
    other=matched_plan(replay,pairs,approved,43)
    assert other['schedule']!=plan['schedule'] and other['selected_pair_ids']==plan['selected_pair_ids']
    with pytest.raises(ValueError,match='approved'):matched_plan(replay,pairs,set(),42)
    with pytest.raises(ValueError):matched_plan(replay,pairs[:-1],approved,42)

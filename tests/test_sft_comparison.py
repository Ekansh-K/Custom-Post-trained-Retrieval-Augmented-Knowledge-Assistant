from copy import deepcopy
import pytest
from posttrain.rl.corrections import correction_trace
from posttrain.rl.sft_comparison import retain_native_reasoning,training_plan,teaching_trace
from test_hotpot_corrections import case


def test_native_reasoning_is_exact_conditioning_and_wrong_answer_is_removed():
    tok,data,source,retrieve,cfg=case(complete=True,searched=False)
    turn=source['turns'][-1];start=turn['start']
    text='I should use the displayed evidence. <answer>Paris</answer>'
    ids=tok.encode(text)
    source['input_ids']=source['input_ids'][:start]+ids
    source['action_mask']=[0]*start+[1]*len(ids)
    turn.update(text=text,end=len(source['input_ids']))
    original,kind=correction_trace(tok,data,'train',source,retrieve,cfg)
    assert kind=='answer_repair'
    kept=retain_native_reasoning(tok,source,original);cut=kept['source_prefix_tokens']
    assert kept['trajectory']['input_ids'][:cut]==source['input_ids'][:cut]
    assert not any(kept['trajectory']['action_mask'][:cut])
    assert tok.decode(kept['trajectory']['input_ids'][cut:])=='<answer>Rome</answer>'
    assert kept['native_reasoning_tokens']>0 and 'Paris' not in tok.decode(kept['trajectory']['input_ids'])
    assert original['source_prefix_tokens']==start
    direct=deepcopy(source);direct['input_ids']=source['input_ids'][:start]+tok.encode('<answer>Paris</answer>')
    direct['turns'][-1].update(text='<answer>Paris</answer>',end=len(direct['input_ids']))
    assert retain_native_reasoning(tok,direct,original) is None


def test_schedule_covers_broad_pool_and_changes_real_traces_at_matched_questions():
    ordinary=[{'id':str(i),'trajectory':{'input_ids':[10,11],'action_mask':[0,1]},'mechanism_hold':None} for i in range(4)]
    corrections=[{'id':str(i),'category':'answer_repair' if i<2 else 'search_continuation',
                  'trajectory':{'input_ids':[10,12,11],'action_mask':[0,0,1]},'mechanism_hold':None,
                  'construction':'native_pre_answer_continuation'} for i in range(4)]
    candidates={'broad_candidates':ordinary,'correction_candidates':corrections}
    review={'cases':[{'id':str(i),'decision':'approve'} for i in range(4)],'quarantined':{},'inherited_mechanism_holds':{}}
    cfg={'sft_steps':6,'correction_steps':2,'min_distinct_corrections':2,'seed':42}
    plan=training_plan(candidates,review,cfg)
    assert set(plan['schedule'])==set('0123') and len(plan['schedule'])==6
    for arm in ['answer_repair','search_continuation']:
        assert sum(teaching_trace(plan,arm,i)[2] for i in range(6))==2
        for i in range(6):
            q,trace,changed=teaching_trace(plan,arm,i)
            control,old,_=teaching_trace(plan,'ordinary',i)
            assert q==control and (trace!=old)==changed
    assert plan==training_plan(candidates,review,cfg)
    broken=deepcopy(candidates)
    for item in broken['correction_candidates']:item['trajectory']=deepcopy(ordinary[0]['trajectory'])
    with pytest.raises(ValueError,match='Insufficient'):training_plan(broken,review,cfg)


def test_joint_plan_preserves_order_and_uses_distinct_fixed_budget_corrections():
    from copy import deepcopy
    from posttrain.rl.sft_comparison import joint_training_plan,teaching_trace
    parent={'schedule':[str(i) for i in range(8)],'ordinary':{str(i):{'input_ids':[0,i],'action_mask':[0,1]} for i in range(8)},
            'corrections':{str(i):{'category':'answer_repair' if i<4 else 'search_continuation','trajectory':{'input_ids':[1,i],'action_mask':[0,1]}} for i in range(8)},
            'replacement_steps':{'answer_repair':[0,1,2,3],'search_continuation':[4,5,6,7]}}
    saved=deepcopy(parent);joint=joint_training_plan(parent,2,42)
    assert parent==saved and joint['schedule']==parent['schedule']
    assert len(joint['replacement_steps']['joint'])==4
    assert all(len(v)==2 for v in joint['joint_components'].values())
    assert sum(teaching_trace(joint,'joint',j)[2] for j in range(8))==4
    assert joint==joint_training_plan(parent,2,42)
    with pytest.raises(ValueError,match='Insufficient'):joint_training_plan(parent,5,42)

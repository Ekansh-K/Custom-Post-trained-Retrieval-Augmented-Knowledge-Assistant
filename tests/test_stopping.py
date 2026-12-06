from copy import deepcopy
import pytest
from posttrain.rl.stopping import first_trigger,recovery_plan,make_branch,audit_branch,clustered_contrast
from test_tool_diagnosis import CharacterTokenizer


def source():
    tok=CharacterTokenizer();texts=['<search>Bridge</search>','<search>bridge</search>']
    ids=tok.encode('public evidence');turns=[]
    for text in texts:
        start=len(ids);ids+=tok.encode(text);turns.append({'text':text,'start':start,'end':len(ids),'kind':'search'})
    return {'id':'train','sampling':{'sample':True},'trajectory':{'input_ids':ids,'turns':turns}}


def test_trigger_and_recovery_plans_are_outcome_blind_with_equal_new_action_allowances():
    tok=CharacterTokenizer();item=source();cfg={'seed':42,'max_searches':2,'max_new_tokens':128,'max_context':2048}
    trigger=first_trigger(item,2);assert trigger['turn_index']==1 and trigger['reasons']==['repeated_query']
    plan=recovery_plan(tok,item,cfg,'sample/train/0');changed=deepcopy(item);changed.update(em=1,gold='private label')
    assert plan==recovery_plan(tok,changed,cfg,'sample/train/0')
    prefix=item['trajectory']['input_ids'][:trigger['prefix_end']]
    assert all(ids[:len(prefix)]==prefix for ids in plan['input_ids'].values())
    assert plan['shared_action_cap']==128 and plan['extra_actions_per_branch']==1 and plan['extra_retrieval_calls']==0
    truth={'answer':'Ada'};text='<answer>Ada</answer>';row=make_branch(plan,'answer_now',tok.encode(text),text,'tag',truth)
    audit_branch(tok,row,plan,'answer_now',truth)
    row['continuation_mask'][0]=1
    with pytest.raises(ValueError,match='mask'):audit_branch(tok,row,plan,'answer_now',truth)
    assert not recovery_plan(tok,item,{**cfg,'max_context':20},'sample/train/0')['eligible']


def test_question_cluster_intervals_do_not_treat_four_correlated_samples_as_independent():
    records=[{'id':q,'a':0,'b':int(q=='q1')} for q in ['q1','q2'] for _ in range(4)]
    result=clustered_contrast(records,'a','b')
    assert result['questions']==2 and result['trajectories']==8
    assert result['delta_question_mean']==.5 and result['ci95_lo']==0 and result['ci95_hi']==1
    assert clustered_contrast([],'a','b') is None


def test_audit_accepts_only_the_explicit_model_eos_when_tokenizer_eos_differs():
    tok=CharacterTokenizer();plan=recovery_plan(tok,source(),{'seed':42,'max_searches':2,'max_new_tokens':128,'max_context':2048},'sample/train/0')
    ids=tok.encode('x');text=tok.decode(ids,skip_special_tokens=True);truth={'answer':'Ada'}
    row=make_branch(plan,'neutral',ids,text,'eos',truth)
    with pytest.raises(ValueError,match='EOS'):audit_branch(tok,row,plan,'neutral',truth)
    audit_branch(tok,row,plan,'neutral',truth,eos_token_ids=[ids[-1]])
    assert row['em']==0
    other=make_branch(plan,'neutral',[tok.eos_token_id],tok.decode([tok.eos_token_id],skip_special_tokens=True),'eos',truth)
    with pytest.raises(ValueError,match='EOS'):audit_branch(tok,other,plan,'neutral',truth,eos_token_ids=[ids[-1]])

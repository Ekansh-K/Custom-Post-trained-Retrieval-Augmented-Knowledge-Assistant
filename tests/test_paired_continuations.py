from copy import deepcopy
import pytest
from posttrain.rl.paired_continuations import ordinary_teacher,continuation_teacher,audit_teacher,query_allowed,correction_reader_plan
from posttrain.rl.trajectory import Trajectory,observation_ids,search_prompt
from posttrain.generate.run import _render_prompt
from test_tool_diagnosis import CharacterTokenizer


def fixture():
    tok=CharacterTokenizer();cfg={'seed':42,'teacher_query_candidates':32,'max_searches':2,'max_context':2048,'max_prompt_tokens':768,
      'max_new_tokens':128,'max_observation_tokens':128,'k':1,'passage_tokens':64}
    corpus=[{'title':a,'text':b} for a,b in [('Alpha','Alpha was born in1900.'),('Beta','Beta was born in1910.'),('Away','Unrelated content.'),('Other','More material.')]]
    row={'id':'q','type':'comparison','question':'Was Alpha or Beta born first?','answer':'Alpha',
      'paragraphs':[{'title':'Alpha','sentences':['Alpha was born in1900.']},{'title':'Beta','sentences':['Beta was born in1910.']}],
      'supporting_facts':[{'title':'Alpha','sent_id':0},{'title':'Beta','sent_id':0}]}
    initial=[{'title':'Intro','text':'Read about Alpha and Beta.'}];docs={p['title']:p for p in corpus}
    return tok,cfg,corpus,row,initial,lambda q:[docs[q]]


def test_named_comparison_choices_can_be_queried_without_inventing_answer_queries():
    tok,cfg,corpus,row,initial,retrieve=fixture();item,why=ordinary_teacher(tok,row,initial,retrieve,corpus,cfg)
    assert why=='structurally_eligible' and set(item['trajectory']['queries'])=={'Alpha','Beta'}
    audit_teacher(tok,row,initial,retrieve,cfg,item)
    assert query_allowed(row,'Alpha',row['question'],[])
    assert not query_allowed({**row,'question':'Who was born first?'},'Alpha','Alpha is here',[])
    assert not query_allowed({**row,'type':'bridge'},'Alpha',row['question'],[])


def source_after_first(tok,item):
    full=item['trajectory'];cut=full['turns'][1]['start'];first=full['turns'][0]
    trace=Trajectory(full['input_ids'][:cut],full['action_mask'][:cut],turns=[deepcopy(first)],queries=[full['queries'][0]],retrieved_titles=[full['retrieved_titles'][0]])
    action='<answer>Beta</answer>';start=len(trace.input_ids);trace.append(tok.encode(action),action=True)
    trace.turns.append({'start':start,'end':len(trace.input_ids),'text':action,'kind':'answer','stop_reason':'tag'})
    trace.final_answer='Beta';trace.stop_reason='answer'
    return {'id':'q','em':0,'trajectory':trace.to_dict(),'observations':[{'used_ids':full['input_ids'][first['end']:cut]}]}


def test_native_prefix_is_preserved_but_not_targeted_and_reader_answers_are_hidden():
    tok,cfg,corpus,row,initial,retrieve=fixture();ordinary,_=ordinary_teacher(tok,row,initial,retrieve,corpus,cfg)
    source=source_after_first(tok,ordinary);item,why=continuation_teacher(tok,row,initial,source,retrieve,corpus,cfg)
    assert why=='structurally_eligible';audit_teacher(tok,row,initial,retrieve,cfg,item,source)
    cut=item['source_prefix_tokens'];assert not any(item['trajectory']['action_mask'][:cut])
    assert item['trajectory']['input_ids'][:cut]==source['trajectory']['input_ids'][:cut]
    p=correction_reader_plan(tok,row,initial,item,source,corpus,cfg)
    assert len(p['input_ids']['real'])==len(p['input_ids']['distractor'])
    assert p['input_ids']['real']==item['trajectory']['input_ids'][:item['trajectory']['turns'][-1]['start']]
    corrupt=deepcopy(item);corrupt['trajectory']['action_mask'][cut-1]=1
    with pytest.raises(ValueError,match='prefix/mask'):audit_teacher(tok,row,initial,retrieve,cfg,corrupt,source)


def test_failed_first_search_can_be_conditioning_without_becoming_a_target():
    tok,cfg,corpus,row,initial,retrieve=fixture()
    initial=[{'title':'Intro','text':'Alpha was born in1900. Read about Beta.'}]
    prompt=tok.encode(_render_prompt(tok,tok,search_prompt(row['question'],initial)),add_special_tokens=False)
    trace=Trajectory(prompt,[0]*len(prompt));action='<search>Away</search>';start=len(trace.input_ids);trace.append(tok.encode(action),action=True)
    trace.turns.append({'start':start,'end':len(trace.input_ids),'text':action,'kind':'search','stop_reason':'tag'})
    observed=observation_ids(tok,[{'title':'Away','text':'Unrelated content.'}],cfg['max_observation_tokens']);trace.append(observed,action=False)
    trace.queries=['Away'];trace.retrieved_titles=['Away'];cut=len(trace.input_ids)
    answer='<answer>Beta</answer>';trace.append(tok.encode(answer),action=True);trace.turns.append({'start':cut,'end':len(trace.input_ids),'text':answer,'kind':'answer','stop_reason':'tag'});trace.final_answer='Beta';trace.stop_reason='answer'
    source={'id':'q','em':0,'trajectory':trace.to_dict(),'observations':[{'used_ids':observed}]}
    assert continuation_teacher(tok,row,initial,source,retrieve,corpus,cfg)[1]=='first_search_added_no_annotated_fact'
    settings={**cfg,'require_prior_fact_gain':False};item,reason=continuation_teacher(tok,row,initial,source,retrieve,corpus,settings)
    assert reason=='structurally_eligible' and item['trajectory']['queries']==['Beta']
    assert not item['source_first_search_gained_fact'] and not any(item['trajectory']['action_mask'][:cut])
    audit_teacher(tok,row,initial,retrieve,settings,item,source)
    bad=deepcopy(item);bad['trajectory']['action_mask'][cut-1]=1
    with pytest.raises(ValueError,match='prefix/mask'):audit_teacher(tok,row,initial,retrieve,settings,bad,source)

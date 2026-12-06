from copy import deepcopy
import pytest
from posttrain.rl.bridge import build_path,find_path,reader_plan
from posttrain.rl.trajectory import observation
from test_tool_diagnosis import CharacterTokenizer


def fixture():
    tok=CharacterTokenizer();cfg={'seed':42,'max_new_tokens':128,'max_context':2048,'max_observation_tokens':128,
      'first_query_candidates':16,'second_query_candidates':16,'k':1,'passage_tokens':64}
    corpus=[{'title':'Alpha','text':'Alpha links Beta.'},{'title':'Beta','text':'Beta leads Gamma.'},
            {'title':'Elsewhere','text':'Unrelated content.'},{'title':'Else','text':'Different material.'}]
    initial=[{'title':'Intro','text':'Read about Alpha.'}]
    row={'id':'q','question':'Where does Alpha lead?','answer':'Gamma',
       'paragraphs':[{'title':'Alpha','sentences':['Alpha links Beta.']},{'title':'Beta','sentences':['Beta leads Gamma.']}],
       'supporting_facts':[{'title':'Alpha','sent_id':0},{'title':'Beta','sent_id':0}]}
    docs={p['title']:p for p in corpus};return tok,cfg,corpus,initial,row,lambda q:[docs[q]]


def test_public_bridge_disclosure_exact_masks_and_evidence_control():
    tok,cfg,corpus,initial,row,retrieve=fixture();p=build_path(tok,row,initial,retrieve,cfg,['Alpha','Beta'])
    assert p['initial_fact_ids']==[] and [r['new_fact_ids'] for r in p['ledger']]==[[0],[1]]
    assert all(not bit for bit in p['trajectory']['action_mask'][:p['trajectory']['turns'][0]['start']])
    plans=reader_plan(tok,p,row,initial,corpus,cfg)
    assert len(plans['input_ids']['two_hop'])==len(plans['input_ids']['second_distractor'])
    cut=p['trajectory']['turns'][1]['end']
    assert plans['input_ids']['two_hop'][:cut]==plans['input_ids']['second_distractor'][:cut]
    assert plans['control_new_fact_ids']==[] and plans['shared_action_cap']==128
    found,record=find_path(tok,row,initial,retrieve,corpus,cfg)
    assert found==p and record['reason']=='eligible_bridge'


def test_bridge_rejects_answer_leak_already_disclosed_query_and_invalid_facts():
    tok,cfg,corpus,initial,row,retrieve=fixture()
    with pytest.raises(ValueError,match='already available'):
        build_path(tok,{**row,'question':'Where do Alpha and Beta lead?'},initial,retrieve,cfg,['Alpha','Beta'])
    with pytest.raises(ValueError,match='already visible'):
        build_path(tok,row,[{'title':'Intro','text':'Alpha and Gamma are present.'}],retrieve,cfg,['Alpha','Beta'])
    wrong=deepcopy(row);wrong['supporting_facts'][0]['sent_id']=99
    assert find_path(tok,wrong,initial,retrieve,corpus,cfg)[1]['reason']=='invalid_support_annotation'
    with pytest.raises(ValueError,match='Each bridge query'):
        build_path(tok,row,initial,lambda q:[{'title':q,'text':'No supporting sentences.'}],cfg,['Alpha','Beta'])


def test_public_title_alias_returns_only_the_observed_spelling():
    from posttrain.rl.bridge import public_titles,title_key
    row={'id':'q','question':"Harper's Mansion location?",'answer':'highway'}
    corpus=[{'title':'Harper’s Mansion'},{'title':'Highway'}]
    found=public_titles(corpus,row['question'],set(),row,{'seed':42},'first')
    assert "Harper's Mansion" in found and 'Harper’s Mansion' not in found
    assert title_key("Harper's Mansion")==title_key('Harper’s Mansion')

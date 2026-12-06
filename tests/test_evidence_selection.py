import hashlib
import json
from pathlib import Path

import pytest

from posttrain.rl.evidence import EvidenceEnvironment, validate_data
from posttrain.rl.repair import fingerprint
from test_tool_diagnosis import CharacterTokenizer


def test_query_windows_keep_same_documents_and_find_nonprefix_text():
    tok=CharacterTokenizer()
    corpus=[{'doc_id':'A','title':'A','text':'irrelevant '*20+'RareBridge supplies the answer. '+'tail '*25},
            {'doc_id':'B','title':'B','text':'unrelated filler'}]
    cfg={'k':1,'passage_tokens':96,'window_stride':32}
    env=EvidenceEnvironment(corpus,tok,cfg)
    prefix,_=env.pack('RareBridge?', 'RareBridge',False)
    window,spans=env.pack('RareBridge?', 'RareBridge',True)
    assert [p['title'] for p in prefix]==[p['title'] for p in window]==['A']
    assert 'RareBridge' not in prefix[0]['text'] and 'RareBridge' in window[0]['text']
    assert spans[0]['start_token']>0 and len(tok.encode(window[0]['text']))<=96
    assert env.pack('the and','the and',True)==env.pack('the and','the and',False)
    # No question answer or support labels are accepted by the selection API.
    assert env.pack('RareBridge?','RareBridge',True)==(window,spans)
    from posttrain.rl.evidence import fixed_query_coverage
    row={'id':'q','question':'RareBridge?','paragraphs':[{'title':'A','sentences':['RareBridge supplies the answer.']}],
         'supporting_facts':[{'title':'A','sent_id':0}]}
    cfg['max_observation_tokens']=256
    counterfactual=fixed_query_coverage(env,[{'id':'q','trajectory':{'queries':['RareBridge']}}],{'dev':[row]})[0]
    assert not counterfactual['conditions']['prefix']['complete']
    assert counterfactual['conditions']['search_windows']['complete']
    assert counterfactual['conditions']['all_windows']['gained_over_prefix']==[0]


def test_fresh_split_rejects_previous_questions_and_reserved_ids():
    row={'id':'new','question':'Where was Ada born?'}
    data={'train':[],'dev':[row],'data_hash':fingerprint([row]),'excluded_ids':['old'],
        'reserved_audit_ids':['reserved'],'excluded_question_hashes':[]}
    validate_data(data,[])
    data['excluded_ids']=['new']
    with pytest.raises(ValueError,match='IDs overlap'):validate_data(data,[])
    data['excluded_ids']=[]
    from posttrain.eval.metrics import normalize_answer
    data['excluded_question_hashes']=[fingerprint(normalize_answer(row['question']))]
    with pytest.raises(ValueError,match='content overlaps'):validate_data(data,[])


@pytest.mark.parametrize('documents',[False,True],ids=['windows','documents'])
def test_real_frozen_evidence_run_and_independent_audit(tmp_path,monkeypatch,documents):
    torch=pytest.importorskip('torch')
    pytest.importorskip('peft')
    from tokenizers import Tokenizer,models,pre_tokenizers
    from transformers import Qwen2Config,Qwen2ForCausalLM,PreTrainedTokenizerFast
    from posttrain.rl.evidence import run,review
    from posttrain.rl.repair import load_model,adapter_state,state_hash
    torch.set_num_threads(1);torch.manual_seed(42)
    base=tmp_path/'base'
    backend=Tokenizer(models.WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'yes':3,'no':4},unk_token='[UNK]'))
    backend.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
    tok.chat_template="{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tok.save_pretrained(base)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=5,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=512,bos_token_id=None,
        eos_token_id=2,pad_token_id=1,tie_word_embeddings=True)).save_pretrained(base)
    cfg=json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg.update(cfg['profiles']['document-selection' if documents else 'evidence-selection'])
    cfg.update(model_id=str(base),lora_r=2,max_context=512,max_prompt_tokens=256,max_new_tokens=4,
        max_observation_tokens=32,passage_tokens=8,k=1,window_stride=4,dev_rows=2,max_diagnostic_seconds=30,
        source_hash='local-evidence-test')
    model,_=load_model(cfg);source=tmp_path/'input';model.save_pretrained(source)
    spec={'name':'sft192','state_hash':state_hash(adapter_state(model))}
    for key,name in [('weights','adapter_model.safetensors'),('adapter_config','adapter_config.json')]:
        spec[key]={'filename':name,'sha256':hashlib.sha256((source/name).read_bytes()).hexdigest()}
    row={'id':'fresh','question':'Ada yes?','answer':'yes','paragraphs':[{'title':'Ada','sentences':['yes']}],
         'supporting_facts':[{'title':'Ada','sent_id':0}]}
    data={'train':[],'dev':[row,{**row,'id':'invalid','question':'Ada no?',
        'supporting_facts':[{'title':'Ada','sent_id':1}]}],
        'corpus':[{'doc_id':'Ada','title':'Ada','text':'yes'},{'doc_id':'Other','title':'Other','text':'no'}],
        'excluded_ids':['past'],'reserved_audit_ids':['reserved'],'excluded_question_hashes':[],
        'evidence_parent':{'adapter':spec}}
    data['data_hash']=fingerprint(data['dev'])
    if documents:
        cfg.update(k=3,candidate_k=20)
        data['corpus'] += [{'doc_id':'Third','title':'Third','text':'yes no'},
                          {'doc_id':'Fourth','title':'Fourth','text':'no yes'}]
    def forbidden(*args,**kwargs):raise AssertionError('Frozen evidence run cannot construct an optimizer')
    monkeypatch.setattr(torch.optim,'AdamW',forbidden)
    output=tmp_path/'results'
    run(cfg,output,['past'],prepared_data=data,input_root=source)
    result=review(output,expected_source_hash=cfg['source_hash'])
    assert result['training_updates']==0 and result['fresh_base_reload_exact']
    assert all(c['n']==2 and c['coverage_eligible']==1 for c in result['conditions'].values())
    from posttrain.rl.evidence import comparison_arms
    _,search,all_evidence=comparison_arms(cfg)
    assert set(result['contrasts'])=={search+'_minus_prefix',all_evidence+'_minus_prefix',all_evidence+'_minus_'+search}
    if documents:
        records=output/'selection_records.json';original=records.read_text()
        records.write_text('{}')
        with pytest.raises(ValueError,match='selection records differ'):review(output,expected_source_hash=cfg['source_hash'])
        records.write_text(original)
    p=output/(all_evidence+'.json');saved=p.read_text();rows=json.loads(saved)
    rows[0]['trajectory']['action_mask'][0]=1;p.write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='action mask'):review(output,expected_source_hash=cfg['source_hash'])
    p.write_text(saved)
    plan=output/'packing_plan.json';saved_plan=plan.read_text();value=json.loads(saved_plan)
    value[0]['arms'][all_evidence]['prompt_ids'][0]+=1;plan.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='packing plan differs'):review(output,expected_source_hash=cfg['source_hash'])
    plan.write_text(saved_plan)
    (output/'training_state.pt').write_bytes(b'forbidden')
    with pytest.raises(ValueError,match='training or final-test'):review(output,expected_source_hash=cfg['source_hash'])


def test_top20_selection_uses_only_visible_new_terms_and_keeps_anchor():
    tok=CharacterTokenizer()
    corpus=[{'doc_id':title,'title':title,'text':text} for title,text in
            [('A','alpha first'),('B','alpha duplicate'),('C','alpha duplicate'),('D','beta useful')]]
    cfg={'document_selection':True,'k':3,'candidate_k':4,'coverage_mass':0.75,'passage_tokens':32}
    def environment(items):
        env=EvidenceEnvironment(items,tok,cfg,{'alpha':['A','B','C']})
        env.index.search=lambda query,k:[(t,float(10-i)) for i,t in enumerate('ABCD')][:k]
        return env
    env=environment(corpus)
    assert env.select_documents('alpha beta','alpha')==['A','D','B']
    # Verify the objective independently on the first non-anchor selection.
    step=next(iter(env.selection_records.values()))['steps'][0]
    expected=0.75*env.idf['beta']/(env.idf['alpha']+env.idf['beta'])+0.25/4
    assert step['score']==pytest.approx(expected) and step['new_terms']==['beta']
    baseline,_=env.pack_arm('alpha beta','alpha','prefix')
    unchanged,_=env.pack_arm('alpha beta','alpha','search_documents',initial=True)
    selected,_=env.pack_arm('alpha beta','alpha','search_documents')
    assert baseline==unchanged and [p['title'] for p in selected]==['A','D','B']
    assert all(len(tok.encode(p['text']))<=32 for p in selected)
    # A query term behind the prefix cannot influence the document score.
    hidden=[{**p,'text':'unrelated '*10+' beta'} if p['title']=='D' else p for p in corpus]
    assert environment(hidden).select_documents('alpha beta','alpha')==['A','B','C']
    # With no usable terms, rank preference recovers the baseline order.
    assert env.select_documents('the and','the and')==['A','B','C']

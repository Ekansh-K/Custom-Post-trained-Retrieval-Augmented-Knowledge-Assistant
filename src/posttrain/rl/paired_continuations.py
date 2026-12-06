"""Paired ordinary teachers and search continuations from actual training states.

Queries come from public text. Supporting labels check teacher eligibility only.
A name present among comparison choices may be queried even when it is the
reference answer. This never introduces an answer string absent from the question.
"""
from posttrain.eval.metrics import exact_match,normalize_answer
from posttrain.generate.run import _render_prompt
from posttrain.rl.access import fingerprint
from posttrain.rl.bridge import public_titles,title_key
from posttrain.rl.diagnose import oracle_pack
from posttrain.rl.grounded import literal,visible_facts
from posttrain.rl.search_format import parse_model_turn
from posttrain.rl.trajectory import Trajectory,observation,observation_ids,search_prompt


def query_allowed(row,query,public,previous):
    comparison_choice=row.get('type')=='comparison' and literal(query,row['question'])
    return (literal(query,public) and title_key(query) not in {title_key(q) for q in previous}
            and (title_key(query)!=title_key(row['answer']) or comparison_choice))


def best_query(tok,row,evidence,public,previous,retrieve,corpus,cfg):
    facts=visible_facts(row,evidence);options=[]
    queries=public_titles(corpus,public,{normalize_answer(q) for q in previous},row,cfg,
                         ['paired',len(previous)],allow_named_comparison=True)
    for query in queries[:cfg['teacher_query_candidates']]:
        if not query_allowed(row,query,public,previous):continue
        passages=retrieve(query);ids=observation_ids(tok,passages,cfg['max_observation_tokens'])
        text=tok.decode(ids,skip_special_tokens=True);after=visible_facts(row,evidence+'\n'+text)
        if after-facts:options.append((-len(after-facts),fingerprint(query),query,passages,ids,text,after))
    return min(options,key=lambda p:p[:2]) if options else None


def append_query(tok,trace,query,passages,ids):
    action='<search>'+query+'</search>';start=len(trace.input_ids)
    trace.append(tok.encode(action,add_special_tokens=False),action=True)
    trace.turns.append({'start':start,'end':len(trace.input_ids),'text':action,'kind':'search','stop_reason':'supervised'})
    trace.queries.append(query);trace.retrieved_titles.extend(p['title'] for p in passages);trace.append(ids,action=False)


def append_answer(tok,row,trace):
    action='<answer>'+row['answer']+'</answer>';ids=tok.encode(action,add_special_tokens=False)
    if tok.eos_token_id is not None:ids.append(tok.eos_token_id)
    start=len(trace.input_ids);trace.append(ids,action=True)
    trace.turns.append({'start':start,'end':len(trace.input_ids),'text':action,'kind':'answer','stop_reason':'supervised'})
    trace.final_answer=row['answer'];trace.stop_reason='supervised'


def fits(trace,cfg):
    return len(trace.input_ids)<=cfg['max_context'] and all(0<t['end']-t['start']<=cfg['max_new_tokens'] for t in trace.turns)


def ordinary_teacher(tok,row,initial,retrieve,corpus,cfg):
    if oracle_pack(row) is None:return None,'invalid_support_annotation'
    evidence=observation(initial);public=row['question']+'\n'+evidence;facts=visible_facts(row,evidence)
    # A literal answer is not a comparison solution merely because it names a
    # choice. Other incomplete-support cases with a visible answer need review.
    if row.get('type')!='comparison' and len(facts)<len(row['supporting_facts']) and literal(normalize_answer(row['answer']),normalize_answer(evidence)):
        return None,'visible_bridge_answer_mechanism_hold'
    prefix=tok.encode(_render_prompt(tok,tok,search_prompt(row['question'],initial)),add_special_tokens=False)
    trace=Trajectory(list(prefix),[0]*len(prefix));ledger=[]
    for _ in range(cfg['max_searches']):
        if len(facts)==len(row['supporting_facts']):break
        chosen=best_query(tok,row,evidence,public,trace.queries,retrieve,corpus,cfg)
        if chosen is None:return None,'no_bounded_public_query_gain'
        _,_,query,more,ids,text,after=chosen
        append_query(tok,trace,query,more,ids);ledger.append({'query':query,'new_fact_ids':sorted(after-facts)})
        evidence+='\n'+text;public+='\n'+text;facts=after
    if len(facts)!=len(row['supporting_facts']):return None,'incomplete_support'
    append_answer(tok,row,trace)
    if not fits(trace,cfg):return None,'budget'
    return {'id':row['id'],'trajectory':trace.to_dict(),'evidence_gains':ledger,'training_approved':False},'structurally_eligible'


def continuation_teacher(tok,row,initial,source,retrieve,corpus,cfg):
    old=source['trajectory']
    if source['em'] or old['stop_reason']!='answer':return None,'not_an_answered_error'
    if len(old['queries'])!=1 or len(source['observations'])!=1:return None,'requires_one_prior_search'
    if oracle_pack(row) is None:return None,'invalid_support_annotation'
    cut=old['turns'][-1]['start'];prefix=old['input_ids'][:cut]
    evidence=observation(initial);before=visible_facts(row,evidence)
    observed=tok.decode(source['observations'][0]['used_ids'],skip_special_tokens=True)
    evidence+='\n'+observed;facts=visible_facts(row,evidence)
    if cfg.get('require_prior_fact_gain',True) and not facts-before:return None,'first_search_added_no_annotated_fact'
    if len(facts)==len(row['supporting_facts']):return None,'support_already_complete'
    if row.get('type')!='comparison' and literal(normalize_answer(row['answer']),normalize_answer(evidence)):
        return None,'visible_bridge_answer_mechanism_hold'
    public=row['question']+'\n'+evidence
    chosen=best_query(tok,row,evidence,public,old['queries'],retrieve,corpus,cfg)
    if chosen is None:return None,'no_bounded_public_query_gain'
    _,_,query,more,ids,text,after=chosen
    if len(after)!=len(row['supporting_facts']):return None,'second_search_incomplete'
    trace=Trajectory(list(prefix),[0]*len(prefix));append_query(tok,trace,query,more,ids);append_answer(tok,row,trace)
    if not fits(trace,cfg):return None,'budget'
    result={'id':row['id'],'trajectory':trace.to_dict(),'source_prefix_tokens':cut,'source_episode_hash':fingerprint(old),
       'previous_queries':old['queries'],'evidence_gains':[{'query':query,'new_fact_ids':sorted(after-facts)}],
       'canonical_supervised_eos':tok.eos_token_id,'training_approved':False}
    if not cfg.get('require_prior_fact_gain',True):
        result.update(prior_fact_gain_required=False,source_first_search_gained_fact=bool(facts-before))
    return result,'structurally_eligible'


def audit_teacher(tok,row,initial,retrieve,cfg,item,source=None):
    """Rebuild token spans, public availability, observations, gains and targets."""
    trace=item['trajectory'];ids=trace['input_ids'];mask=[0]*len(ids)
    prompt=tok.encode(_render_prompt(tok,tok,search_prompt(row['question'],initial)),add_special_tokens=False)
    evidence=observation(initial);previous=[]
    if source is None:
        cursor=len(prompt)
        if ids[:cursor]!=prompt:raise ValueError('Ordinary prompt differs')
    else:
        old=source['trajectory'];cursor=old['turns'][-1]['start'];previous=list(old['queries'])
        if source['em'] or old['stop_reason']!='answer' or len(previous)!=1:raise ValueError('Invalid continuation source')
        if (cursor!=item['source_prefix_tokens'] or ids[:cursor]!=old['input_ids'][:cursor]
             or item['source_episode_hash']!=fingerprint(old) or any(trace['action_mask'][:cursor])):raise ValueError('Native prefix/mask differs')
        before=visible_facts(row,evidence)
        evidence+='\n'+tok.decode(source['observations'][0]['used_ids'],skip_special_tokens=True)
        facts=visible_facts(row,evidence)
        if (cfg.get('require_prior_fact_gain',True) and not facts-before) or len(facts)==len(row['supporting_facts']):raise ValueError('Source is not a missing-evidence continuation')
        if not cfg.get('require_prior_fact_gain',True) and (item.get('prior_fact_gain_required') is not False or item.get('source_first_search_gained_fact')!=bool(facts-before)):raise ValueError('Source first-search gain metadata differs')
    public=row['question']+'\n'+evidence;queries=[];titles=[];ledger=[]
    for index,turn in enumerate(trace['turns']):
        start,end=turn['start'],turn['end']
        if start!=cursor or not 0<end-start<=cfg['max_new_tokens'] or end>len(ids):raise ValueError('Teacher action bounds differ')
        text=tok.decode(ids[start:end],skip_special_tokens=True);parsed=parse_model_turn(text);mask[start:end]=[1]*(end-start)
        if text!=turn['text'] or parsed['kind']!=turn['kind']:raise ValueError('Teacher action text/kind differs')
        if parsed['kind']=='search':
            q=parsed['query']
            if not query_allowed(row,q,public,previous+queries):raise ValueError('Unavailable/repeated/answer-supplied query')
            more=retrieve(q);observed=observation_ids(tok,more,cfg['max_observation_tokens'])
            if index+1==len(trace['turns']) or ids[end:trace['turns'][index+1]['start']]!=observed:raise ValueError('Teacher observation differs')
            before=visible_facts(row,evidence);decoded=tok.decode(observed,skip_special_tokens=True);evidence+='\n'+decoded;public+='\n'+decoded
            gained=visible_facts(row,evidence)-before
            if not gained:raise ValueError('Teacher query adds no fact')
            ledger.append({'query':q,'new_fact_ids':sorted(gained)});queries.append(q);titles.extend(p['title'] for p in more);cursor=end+len(observed)
        elif parsed['kind']=='answer':
            if index!=len(trace['turns'])-1 or not exact_match(parsed['answer'],row['answer']) or ids[end-1]!=tok.eos_token_id:raise ValueError('Canonical answer/EOS differs')
            if len(visible_facts(row,evidence))!=len(row['supporting_facts']):raise ValueError('Teacher answer lacks support')
            cursor=end
        else:raise ValueError('Malformed teacher action')
    if (cursor!=len(ids) or len(ids)>cfg['max_context'] or mask!=trace['action_mask'] or queries!=trace['queries']
         or titles!=trace['retrieved_titles'] or ledger!=item['evidence_gains'] or len(previous+queries)>cfg['max_searches']
         or trace['final_answer']!=row['answer']):raise ValueError('Teacher mask/ledger/budget differs')


def correction_reader_plan(tok,row,initial,item,source,corpus,cfg):
    from posttrain.rl.diagnose import crop_passages,distractors,matched_observation
    trace=item['trajectory'];query_turn,answer_turn=trace['turns']
    real=trace['input_ids'][:answer_turn['start']]
    observed=real[query_turn['end']:]
    forbidden={p['title'] for p in initial+row['paragraphs']}|set(trace['retrieved_titles'])|set(source['trajectory']['retrieved_titles'])
    docs=crop_passages(tok,distractors(corpus,row['id'],'paired-second:'+trace['queries'][0],forbidden,cfg['k']),cfg['passage_tokens'])
    matched=matched_observation(tok,docs,observed)
    inputs={'real':real,'distractor':real[:query_turn['end']]+matched}
    cap=min(cfg['max_new_tokens'],*(cfg['max_context']-len(ids) for ids in inputs.values()))
    if cap!=cfg['max_new_tokens']:raise ValueError('Reader probe cannot fit full action budget')
    return {'id':row['id'],'eligible':True,'shared_action_cap':cap,'input_ids':inputs,
        'distractor_observation_ids':matched,'distractor_titles':[p['title'] for p in docs],
        'real_observation_ids':observed,'source_prefix_tokens':item['source_prefix_tokens']}


def selected_collection_ids(teachers,rows,cfg):
    truth={r['id']:r for r in rows};selectable=[t for t in teachers if t['trajectory']['queries']]
    strata={kind:sorted([t['id'] for t in selectable if truth[t['id']]['type']==kind],
        key=lambda i:fingerprint(['paired-source',cfg['seed'],i])) for kind in ['bridge','comparison']}
    selected=[]
    while len(selected)<cfg['max_collection_questions'] and any(strata.values()):
        for kind in ['bridge','comparison']:
            if strata[kind] and len(selected)<cfg['max_collection_questions']:selected.append(strata[kind].pop(0))
    return selected

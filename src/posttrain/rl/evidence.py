"""Frozen evidence packing and document selection on fresh development questions."""
from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

from posttrain.eval.metrics import normalize_answer
from posttrain.generate.run import _render_prompt
from posttrain.retrieve.bm25 import Bm25Index, tokenize
from posttrain.rl.diagnose import (
    audit_episode, checked_input, crop_passages, distractors, episode,
    matched_observation, oracle_pack, paired_contrast, policy_summary, support_visible,
)
from posttrain.rl.repair import adapter_state, fingerprint, load_model, state_hash, write_json
from posttrain.rl.trajectory import observation, observation_ids, search_prompt

ARMS = ('prefix', 'search_windows', 'all_windows')
STOPWORDS = set('a an the is are was were be been of to and or in on at by for from with as which what who whom when where how does did do has have had it its that this these those'.split())


def comparison_arms(cfg):
    return ('prefix', 'search_documents', 'all_documents') if cfg.get('document_selection') else ARMS


class EvidenceEnvironment:
    """Cache BM25 tie choices and select windows without answer/support labels."""
    def __init__(self, corpus, tok, cfg, query_cache=None):
        self.corpus, self.tok, self.cfg = corpus, tok, cfg
        self.docs = {p['title']: p for p in corpus}
        if len(self.docs) != len(corpus) or any(p['doc_id'] != p['title'] for p in corpus):
            raise ValueError('Evidence corpus requires unique canonical titles')
        self.index = Bm25Index(corpus)
        counts = Counter(t for p in corpus for t in set(tokenize(p['text'])))
        self.idf = {t: 1 + math.log((len(corpus)+1)/(n+1)) for t,n in counts.items()}
        self.query_cache = dict(query_cache or {})
        self.tokens = {}
        self.selection_records = {}

    def titles(self, query):
        if query not in self.query_cache:
            self.query_cache[query] = [title for title,score in self.index.search(query, self.cfg['k'])]
        return self.query_cache[query]

    def select_documents(self, question, query):
        """Keep rank one, then greedily cover new visible terms with a rank prior."""
        key = fingerprint([question, query])
        if key in self.selection_records:
            return self.selection_records[key]['selected_titles']
        baseline = self.titles(query)
        # Preserve the control's tied top-k choices. Complete the pool with a
        # stable full-corpus ordering, so top-k backend tie choices cannot remove them.
        order = {title:i for i,title in enumerate(self.docs)}
        scores = dict(self.index.search(query, len(self.corpus)))
        ranked = sorted(scores, key=lambda title:(-scores[title], order[title]))
        pool = (baseline + [t for t in ranked if t not in baseline])[:self.cfg['candidate_k']]
        terms = (set(tokenize(question)) | set(tokenize(query))) - STOPWORDS
        weights = {t:self.idf[t] for t in sorted(terms) if t in self.idf}
        denominator = math.fsum(weights.values())
        visible = {}
        for title in pool:
            body = crop_passages(self.tok, [self.docs[title]], self.cfg['passage_tokens'])[0]['text']
            visible[title] = set(tokenize(title+' '+body)) & weights.keys()
        selected = pool[:1]
        covered = set(visible[selected[0]]) if selected else set()
        steps = []
        mass = self.cfg['coverage_mass']
        while len(selected) < min(self.cfg['k'], len(pool)):
            candidates = []
            for rank,title in enumerate(pool,1):
                if title in selected:continue
                new = visible[title]-covered
                marginal = math.fsum(weights[t] for t in sorted(new))/denominator if denominator else 0.0
                score = mass*marginal+(1-mass)/rank
                candidates.append((score,-rank,title,marginal,sorted(new)))
            score,neg_rank,title,marginal,new = max(candidates, key=lambda x:(x[0],x[1]))
            selected.append(title);covered.update(visible[title])
            steps.append({'title':title,'candidate_rank':-neg_rank,'score':score,
                'marginal_coverage':marginal,'new_terms':new})
        self.selection_records[key] = {'question':question,'query':query,'candidate_titles':pool,
            'candidate_scores':[scores[t] for t in pool], 'baseline_titles':baseline,
            'selected_titles':selected,'steps':steps}
        return selected

    def pack_arm(self, question, query, arm, *, initial=False):
        if self.cfg.get('document_selection'):
            select = arm == 'all_documents' or (not initial and arm == 'search_documents')
            return self.pack(question, query, select=select)
        return self.pack(question, query, arm=='all_windows' or (not initial and arm=='search_windows'))

    def pack(self, question, query, windows=False, *, select=False):
        terms = (set(tokenize(question)) | set(tokenize(query))) - STOPWORDS
        passages, spans = [], []
        limit = self.cfg['passage_tokens']
        for title in (self.select_documents(question,query) if select else self.titles(query)):
            if title not in self.tokens:
                self.tokens[title] = self.tok.encode(self.docs[title]['text'], add_special_tokens=False)
            ids = self.tokens[title]
            starts = [0]
            if windows and len(ids) > limit:
                starts = sorted(set(range(0, len(ids)-limit+1, self.cfg['window_stride'])) | {len(ids)-limit})
            candidates = []
            for start in starts:
                text = self.tok.decode(ids[start:start+limit], skip_special_tokens=True)
                # Keep decoded fragments within the same passage-token maximum.
                if start and len(self.tok.encode(text,add_special_tokens=False))>limit:
                    text = crop_passages(self.tok, [{'title':title,'text':text}], limit)[0]['text']
                score = math.fsum(self.idf.get(t, 0) for t in sorted(terms & set(tokenize(text))))
                candidates.append((score, -start, text))
            score, negstart, text = max(candidates, key=lambda v:(v[0],v[1]))
            passages.append({'title':title,'text':text})
            spans.append({'title':title,'start_token':-negstart,'end_token':min(-negstart+limit,len(ids)),
                'source_tokens':len(ids),'selected_tokens':len(self.tok.encode(text,add_special_tokens=False)),
                'query_overlap_idf':score})
        return passages, spans


def validate_data(data, excluded_ids):
    ids=[r['id'] for r in data['dev']]
    if data['train'] or len(ids)!=len(set(ids)):
        raise ValueError('Evidence comparison requires unique fresh dev questions and no training rows')
    if set(ids) & (set(excluded_ids)|set(data['excluded_ids'])|set(data['reserved_audit_ids'])):
        raise ValueError('Fresh development IDs overlap previous or reserved questions')
    hashes=[fingerprint(normalize_answer(r['question'])) for r in data['dev']]
    if len(hashes)!=len(set(hashes)) or set(hashes)&set(data['excluded_question_hashes']):
        raise ValueError('Fresh development question content overlaps prior data')
    if fingerprint(data['dev'])!=data['data_hash']:
        raise ValueError('Frozen fresh data hash differs')


def packing_plan(env, data, cfg):
    plan=[]
    for row in data['dev']:
        arms={}
        for arm in comparison_arms(cfg):
            passages,spans=env.pack_arm(row['question'],row['question'],arm,initial=True)
            ids=env.tok.encode(_render_prompt(env.tok,env.tok,search_prompt(row['question'],passages)),add_special_tokens=False)
            worst=len(ids)+(cfg['max_searches']+1)*cfg['max_new_tokens']+cfg['max_searches']*cfg['max_observation_tokens']
            if len(ids)>cfg['max_prompt_tokens'] or worst>=cfg['max_context']:
                raise ValueError('Fresh evidence plan exceeds frozen prompt/history budget')
            arms[arm]={'passages':passages,'spans':spans,'prompt_ids':ids}
        plan.append({'id':row['id'],'arms':arms})
    return plan


def fixed_query_coverage(env, rows, data):
    """Offline coverage under the control's queries, without generating answers."""
    facts_by_id={r['id']:r for r in data['dev']}
    report=[]
    for generated in rows:
        row=facts_by_id[generated['id']]
        if oracle_pack(row) is None:continue
        paragraphs={p['title']:p['sentences'] for p in row['paragraphs']}
        sentences=[normalize_answer(paragraphs[f['title']][f['sent_id']]) for f in row['supporting_facts']]
        sets={}
        for arm in comparison_arms(env.cfg):
            initial,_=env.pack_arm(row['question'],row['question'],arm,initial=True)
            observations=[{'used_ids':observation_ids(env.tok,env.pack_arm(row['question'],q,arm)[0],env.cfg['max_observation_tokens'])}
                          for q in generated['trajectory']['queries']]
            text=normalize_answer(observation(initial)+'\n'.join(env.tok.decode(o['used_ids'],skip_special_tokens=True) for o in observations))
            sets[arm]={i for i,s in enumerate(sentences) if s and s in text}
        report.append({'id':row['id'],'baseline_queries':generated['trajectory']['queries'],'total_facts':len(sentences),
            'conditions':{arm:{'visible_facts':sorted(v),'complete':len(v)==len(sentences),
                'gained_over_prefix':sorted(v-sets['prefix']),'lost_from_prefix':sorted(sets['prefix']-v)} for arm,v in sets.items()}})
    return report


def selection_exposure(env, stages, plan, data):
    """Count actual document/observation changes and realized primary token use."""
    result={}
    baseline=stages['prefix']
    questions={r['id']:r['question'] for r in data['dev']}
    for arm in comparison_arms(env.cfg):
        rows=stages[arm]
        count=Counter()
        for item,row,reference in zip(plan,rows,baseline):
            question=questions[row['id']]
            count['initial_document_lists_changed'] += item['arms'][arm]['passages']!=item['arms']['prefix']['passages']
            count['initial_document_slots_changed'] += sum(a['title']!=b['title'] for a,b in
                zip(item['arms'][arm]['passages'],item['arms']['prefix']['passages']))
            count['initial_prompt_tokens'] += row['trajectory']['turns'][0]['start']
            count['observation_tokens'] += sum(len(o['used_ids']) for o in row['observations'])
            count['sampled_action_tokens'] += sum(row['trajectory']['action_mask'])
            count['changed_query_lists'] += row['trajectory']['queries']!=reference['trajectory']['queries']
            count['changed_prediction_strings'] += row['prediction']!=reference['prediction']
            changed=False
            for obs in row['observations']:
                original,_=env.pack_arm(question,obs['query'],'prefix')
                count['search_document_lists_changed'] += [p['title'] for p in original]!=obs['real_titles']
                differs=observation_ids(env.tok,original,env.cfg['max_observation_tokens'])!=obs['real_ids']
                count['search_observations_changed_after_cap'] += differs
                changed |= differs
            count['questions_search_observations_changed'] += changed
        count['max_prompt_tokens']=max(r['trajectory']['turns'][0]['start'] for r in rows)
        count['max_observation_tokens']=max((len(o['used_ids']) for r in rows for o in r['observations']),default=0)
        count['max_history_tokens']=max(len(r['trajectory']['input_ids']) for r in rows)
        result[arm]=dict(count)
    return result


def run(cfg, output, excluded_ids, *, prepared_data=None, input_root='/kaggle/input'):
    import importlib.metadata
    import torch
    data=prepared_data
    if data is None:
        raise ValueError('Frozen evidence selection requires prepared fresh data')
    validate_data(data,excluded_ids)
    if len(data['dev'])!=cfg['dev_rows']:raise ValueError('Fresh development count differs from configuration')
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():raise FileExistsError('Refusing to overwrite evidence run')
    spec=data['evidence_parent']['adapter']
    adapter=root/'adapter';adapter.mkdir()
    for key,name in [('weights','adapter_model.safetensors'),('adapter_config','adapter_config.json')]:
        shutil.copyfile(checked_input(Path(input_root),spec[key]),adapter/name)
    architecture=json.loads((adapter/'adapter_config.json').read_text())
    if (architecture['base_model_name_or_path']!=cfg['model_id'] or architecture['r']!=cfg['lora_r']
            or architecture['lora_alpha']!=2*cfg['lora_r'] or sorted(architecture['target_modules'])!=sorted(['q_proj','k_proj','v_proj','o_proj'])):
        raise ValueError('SFT192 adapter architecture differs')
    write_json(root/'manifest.json',{'config':cfg,'training_updates':0,'final_test_loaded':False,
        'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft','bm25s','numpy','tokenizers']},
        'device':torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'})
    write_json(root/'data.json',data)
    model,tok=load_model({**cfg,'adapter':str(adapter)})
    tok.save_pretrained(root/'tokenizer')
    before=state_hash(adapter_state(model))
    if before!=spec['state_hash']:raise ValueError('Starting SFT192 state differs')
    env=EvidenceEnvironment(data['corpus'],tok,cfg,cfg.get('initial_query_cache'))
    plan=packing_plan(env,data,cfg);write_json(root/'packing_plan.json',plan)
    by_id={p['id']:p for p in plan}
    started=time.monotonic();predictions={}
    arms=comparison_arms(cfg)
    for arm in (*arms,'prefix_reload'):
        if arm=='prefix_reload':
            del model;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            model,_=load_model({**cfg,'adapter':str(adapter)})
            if state_hash(adapter_state(model))!=before:raise ValueError('Fresh-base reload changed adapter')
        rows,controls=[],[]
        for i,row in enumerate(data['dev']):
            if time.monotonic()-started>cfg['max_diagnostic_seconds']:raise TimeoutError('Evidence diagnostic budget exhausted')
            name='prefix' if arm=='prefix_reload' else arm
            initial=by_id[row['id']]['arms'][name]['passages']
            retrieve=lambda query:env.pack_arm(row['question'],query,name)[0]
            real=episode(model,tok,row,initial,retrieve,data['corpus'],cfg,'natural')
            rows.append(real)
            if arm==arms[1]:
                parent=predictions['prefix'][i]['trajectory'];ep=real['trajectory']
                if parent['input_ids'][:parent['turns'][0]['end']]!=ep['input_ids'][:ep['turns'][0]['end']]:
                    raise RuntimeError('Search-only packing changed an action before observation')
            if arm=='prefix_reload':
                if real['trajectory']!=predictions['prefix'][i]['trajectory']:
                    raise RuntimeError('Fresh-base baseline replay differs')
            else:
                control=episode(model,tok,row,initial,retrieve,data['corpus'],cfg,'distractor') if real['trajectory']['queries'] else {**real,'reused_no_search':True}
                a,b=real['trajectory'],control['trajectory']
                if a['input_ids'][:a['turns'][0]['end']]!=b['input_ids'][:b['turns'][0]['end']]:
                    raise RuntimeError('Evidence control changed action before intervention')
                controls.append(control)
            if (i+1)%16==0 or i+1==len(data['dev']):
                write_json(root/(arm+'.json'),rows)
                if arm!='prefix_reload':write_json(root/(arm+'_distractor.json'),controls)
                write_json(root/'query_cache.json',env.query_cache)
                if cfg.get('document_selection'):write_json(root/'selection_records.json',env.selection_records)
                print(json.dumps({'stage':'evidence_selection','arm':arm,'evaluated':i+1,'total':len(data['dev']),'seconds':time.monotonic()-started}),flush=True)
        predictions[arm]=rows
        if state_hash(adapter_state(model))!=before or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError('Frozen evidence comparison changed weights or produced gradients')
    write_json(root/'completed.json',{'training_updates':0,'unchanged_adapter_hash':before,
        'fresh_base_reload_exact':True,'seconds':time.monotonic()-started,'data_hash':data['data_hash']})


def review(directory, *, expected_source_hash):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    root=Path(directory)
    if (root/'hotpot-results').exists():root=root/'hotpot-results'
    read=lambda p:json.loads(p.read_text())
    manifest=read(root/'manifest.json');cfg=manifest['config'];data=read(root/'data.json')
    if cfg['source_hash']!=expected_source_hash:raise ValueError('Accepted evidence source hash differs')
    validate_data(data,data['excluded_ids'])
    if len(data['dev'])!=cfg['dev_rows']:raise ValueError('Fresh development count differs from configuration')
    if manifest['training_updates']!=0 or manifest['final_test_loaded'] or list(root.rglob('training_state.pt')) or list(root.rglob('updates.jsonl')):
        raise ValueError('Frozen evidence run contains training or final-test artifacts')
    spec=data['evidence_parent']['adapter']
    for key,name in [('weights','adapter_model.safetensors'),('adapter_config','adapter_config.json')]:
        if hashlib.sha256((root/'adapter'/name).read_bytes()).hexdigest()!=spec[key]['sha256']:raise ValueError('Frozen adapter file differs')
    state={k.replace('.lora_A.','.lora_A.default.').replace('.lora_B.','.lora_B.default.'):v for k,v in load_file(root/'adapter/adapter_model.safetensors').items()}
    completed=read(root/'completed.json')
    if state_hash(state)!=spec['state_hash'] or completed['unchanged_adapter_hash']!=spec['state_hash'] or completed['training_updates']!=0 or completed['data_hash']!=data['data_hash']:
        raise ValueError('Frozen adapter runtime hash or completion record differs')
    tok=AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True)
    cache=read(root/'query_cache.json');env=EvidenceEnvironment(data['corpus'],tok,cfg,cache)
    if any(cache.get(q)!=titles for q,titles in cfg.get('initial_query_cache',{}).items()):
        raise ValueError('Frozen initial retrieval choices differ')
    for query,titles in cache.items():
        scores=env.index.search(query,len(data['corpus']));mapping=dict(scores)
        chosen=[mapping.get(t,-math.inf) for t in titles]
        if len(set(titles))!=cfg['k'] or chosen!=[v for t,v in scores[:cfg['k']]]:
            raise ValueError('Frozen query cache differs from BM25 scores including ties')
    plan=packing_plan(env,data,cfg)
    if plan!=read(root/'packing_plan.json'):raise ValueError('Initial packing plan differs')
    plans={p['id']:p for p in plan};ids=[r['id'] for r in data['dev']]
    stages={}
    arms=comparison_arms(cfg)
    for arm in (*arms,'prefix_reload'):
        name='prefix' if arm=='prefix_reload' else arm
        for control in ([False] if arm=='prefix_reload' else [False,True]):
            key=arm+('_distractor' if control else '');rows=read(root/(key+'.json'))
            if [r['id'] for r in rows]!=ids:raise ValueError('Fresh comparison IDs changed')
            for row,truth in zip(rows,data['dev']):
                initial=plans[row['id']]['arms'][name]['passages']
                audit_episode(tok,row,truth,initial,cfg)
                for i,obs in enumerate(row['observations']):
                    if obs['query'] not in cache:raise ValueError('Observation query absent from frozen cache')
                    real,_=env.pack_arm(truth['question'],obs['query'],name)
                    real_ids=observation_ids(tok,real,cfg['max_observation_tokens'])
                    used=crop_passages(tok,distractors(data['corpus'],row['id'],obs['query'],{p['title'] for p in real+initial},cfg['k']),cfg['passage_tokens']) if control else real
                    used_ids=matched_observation(tok,used,real_ids) if control else real_ids
                    if (obs['real_titles']!=[p['title'] for p in real] or obs['real_ids']!=real_ids
                            or obs['used_titles']!=[p['title'] for p in used] or obs['used_ids']!=used_ids or len(used_ids)!=len(real_ids)):
                        raise ValueError('Evidence selection or exact-length intervention differs')
                    start=row['trajectory']['turns'][i]['end']
                    if row['trajectory']['input_ids'][start:start+len(used_ids)]!=used_ids:raise ValueError('Observed evidence differs from token history')
                if row['all_support_visible']!=support_visible(truth,initial,row['observations'],tok):raise ValueError('Literal support visibility differs')
                if row['support_annotation_valid']!=(oracle_pack(truth) is not None):raise ValueError('Support annotation validity differs')
            stages[key]=rows
    if cfg.get('document_selection') and read(root/'selection_records.json')!=env.selection_records:
        raise ValueError('Document selection records differ from public-text reconstruction')
    for arm in arms:
        for real,control in zip(stages[arm],stages[arm+'_distractor']):
            a,b=real['trajectory'],control['trajectory']
            if not a['queries'] and a!=b:raise ValueError('No-search control changed tokens')
            if a['input_ids'][:a['turns'][0]['end']]!=b['input_ids'][:b['turns'][0]['end']]:raise ValueError('Evidence control changes first action')
    for a,b,c in zip(stages['prefix'],stages[arms[1]],stages['prefix_reload']):
        x,y=a['trajectory'],b['trajectory']
        if x['input_ids'][:x['turns'][0]['end']]!=y['input_ids'][:y['turns'][0]['end']]:raise ValueError('Search-only packing changes initial action')
        if x!=c['trajectory']:raise ValueError('Exact fresh-base reload differs')
    if not completed['fresh_base_reload_exact']:raise ValueError('Reload completion gate missing')
    summaries={arm:policy_summary(stages[arm],stages[arm+'_distractor'],data,tok,
        {p['id']:p['arms'][arm]['passages'] for p in plan}) for arm in arms}
    baseline_complete={r['id']:support_visible(r,plans[r['id']]['arms']['prefix']['passages'],[],tok)
                       for r in data['dev'] if oracle_pack(r) is not None}
    strata={str(complete):{arm:{'n':sum(v==complete for v in baseline_complete.values()),
        'correct':sum(r['em'] for r in stages[arm] if r['id'] in baseline_complete and baseline_complete[r['id']]==complete)}
        for arm in arms} for complete in [False,True]}
    return {'source_hash':expected_source_hash,'data_hash':data['data_hash'],'training_updates':0,
        'final_test_loaded':False,'unchanged_adapter_hash':spec['state_hash'],'fresh_base_reload_exact':True,
        'initial_plan_hash':fingerprint(plan),'conditions':summaries,
        'selection_exposure':selection_exposure(env,stages,plan,data) if cfg.get('document_selection') else None,
        'baseline_initial_support_strata':strata,
        'fixed_baseline_query_coverage':fixed_query_coverage(env,stages['prefix'],data),
        'contrasts':{a+'_minus_'+b:paired_contrast(stages[b],stages[a]) for a,b in [(arms[1],arms[0]),(arms[2],arms[0]),(arms[2],arms[1])]},
        'runtime':completed,'interpretation':('Fresh development diagnostic of label-free top20-to3 document selection; keep BM25 top1, score remaining visible prefixes for marginal IDF coverage plus rank prior. ' if cfg.get('document_selection') else 'Fresh development diagnostic of label-free within-document windows with unchanged BM25 documents for a given query. ')+
        'Changed policies may issue different queries. Fixed maximum budgets, differing realized token lengths and compute. No reserved-test, deployment or historical9B claim.'}

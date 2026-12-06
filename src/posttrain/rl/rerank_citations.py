"""Frozen learned document ordering and a separate, answer-preserving citation probe."""
import math,re
from posttrain.generate.run import _render_prompt
from posttrain.rl.access import AccessEnvironment,fingerprint
from posttrain.rl.grounded import visible_facts
from posttrain.rl.diagnose import oracle_pack
from posttrain.rl.trajectory import observation


def rank_query(question,query):
    return question+'\nSearch query: '+query


class RerankEnvironment(AccessEnvironment):
    def __init__(self,corpus,prefixes,tok,cfg,score=None):
        super().__init__(corpus,prefixes,tok,cfg);self.score=score;self.rankings={}
    def pool(self,query):
        scores=self.index.search(query,len(self.corpus))
        pool=[t for t,_ in sorted(scores,key=lambda x:(-x[1],self.order[x[0]]))[:self.cfg['pool_k']]]
        if self.cache.get(query,pool[:self.cfg['k']])!=pool[:self.cfg['k']]:raise ValueError('BM25 candidate/control ties differ')
        self.cache.setdefault(query,pool[:self.cfg['k']])
        return pool
    def ranked(self,question,query):
        key=fingerprint([question,query]);pool=self.pool(query);pairs=[[rank_query(question,query),p['title']+' '+p['text']] for p in [self.prefixes[t] for t in pool]]
        if key not in self.rankings:
            if self.score is None:raise ValueError('Missing accepted learned-ranker scores')
            scores,extra=self.score(pairs)
            if len(scores)!=len(pool) or not all(math.isfinite(s) for s in scores):raise ValueError('Nonfinite or missing ranker score')
            self.rankings[key]={'question':question,'query':query,'candidate_titles':pool,'pair_hash':fingerprint(pairs),'scores':scores,**extra}
        record=self.rankings[key]
        if record['question']!=question or record['query']!=query or record['candidate_titles']!=pool or record['pair_hash']!=fingerprint(pairs):raise ValueError('Candidate pool or public scoring text differs')
        scores=record['scores']
        if len(scores)!=len(pool) or not all(math.isfinite(s) for s in scores):raise ValueError('Invalid retained ranker scores')
        ids=sorted(range(len(pool)),key=lambda i:(-scores[i],i))[:self.cfg['k']]
        return [dict(self.prefixes[pool[i]]) for i in ids]
    def pack(self,question,query,arm,*,initial=False):
        if arm=='prefix' or initial:return super().pack(question,query,'prefix',initial=initial)
        if arm!='search_rerank':raise ValueError('Unknown learned-ranking arm')
        return self.ranked(question,query)
    def verify_rankings(self):
        for row in list(self.rankings.values()):self.ranked(row['question'],row['query'])
        self.verify_cache()


def visible_passages(tok,initial,episode):
    """Use only whole initial passages and the actually decoded observation prefixes."""
    selected={p['title']:{'title':p['title'],'text':p['text'],'origin':'initial'} for p in initial}
    for oi,obs in enumerate(episode['observations']):
        blob=tok.decode(obs['used_ids'],skip_special_tokens=True)
        starts=[]
        for title in obs['used_titles']:
            marker='Title: '+title+'\n';pos=blob.find(marker)
            if pos>=0:starts.append((pos,len(marker),title))
        starts.sort()
        for i,(start,width,title) in enumerate(starts):
            end=starts[i+1][0] if i+1<len(starts) else len(blob)
            text=blob[start+width:end].split('</information>',1)[0].strip()
            if not text:continue
            old=selected.get(title)
            if old is None or (text.startswith(old['text'].strip()) and len(text)>len(old['text'])):
                selected[title]={'title':title,'text':text,'origin':'observation:'+str(oi)}
    return [{'passage_id':'P'+str(i+1),**p} for i,p in enumerate(selected.values())]


CITATION_INSTRUCTION=('Select source references for an existing answer. Do not change the answer and do not search. '
 'Choose at most two passage IDs whose text jointly supports that answer to the question. '
 'Return only <answer>P1,P2</answer>, using the needed IDs. If the available passages do not support the answer, return <answer>NONE</answer>.')


def citation_plan(tok,question,episode,initial,cfg):
    passages=visible_passages(tok,initial,episode)
    content='Question: '+question+'\nExisting answer: '+episode['prediction']+'\n\n'+'\n\n'.join(p['passage_id']+'\nTitle: '+p['title']+'\n'+p['text'] for p in passages)
    text=_render_prompt(tok,tok,CITATION_INSTRUCTION+'\n\n'+content)
    ids=tok.encode(text,add_special_tokens=False)
    if len(ids)+cfg['citation_action_tokens']>cfg['max_context']:raise ValueError('Citation prompt exceeds fixed context')
    return {'id':episode['id'],'eligible':bool(episode['prediction']),'passages':passages,'input_ids':ids,'existing_answer':episode['prediction'],
      'source_episode_hash':fingerprint(episode),'max_new_tokens':cfg['citation_action_tokens']}


def parse_citations(text,allowed):
    match=re.fullmatch(r'\s*<answer>\s*(NONE|P[1-9][0-9]*(?:\s*,\s*P[1-9][0-9]*)?)\s*</answer>\s*',text)
    if not match:return {'valid':False,'ids':[],'abstain':False,'reason':'format'}
    raw=match[1];ids=[] if raw=='NONE' else [s.strip() for s in raw.split(',')]
    if len(set(ids))!=len(ids) or not set(ids)<=set(allowed):return {'valid':False,'ids':ids,'abstain':False,'reason':'duplicate_or_unseen_id'}
    return {'valid':True,'ids':ids,'abstain':raw=='NONE','reason':None}


def citation_diagnostics(row,plan,selection):
    """Annotation coverage proxies only. They are not claim-entailment scores."""
    byid={p['passage_id']:p for p in plan['passages']};chosen=[byid[i] for i in selection['ids']] if selection['valid'] else []
    titles=set(p['title'] for p in chosen);gold=set(row['gold_titles']);eligible=oracle_pack(row) is not None
    facts=visible_facts(row,observation(chosen)) if eligible else set();available=visible_facts(row,observation(plan['passages'])) if eligible else set()
    return {'syntax_valid':selection['valid'],'abstain':selection['abstain'],'references':len(chosen),
      'gold_title_precision_proxy':len(titles&gold)/len(titles) if titles else 0.,'gold_title_recall_proxy':len(titles&gold)/len(gold) if gold else None,
      'annotation_eligible':eligible,'cited_fact_ids':sorted(facts) if eligible else None,'available_fact_ids':sorted(available) if eligible else None,
      'complete_support_proxy':len(facts)==len(row['supporting_facts']) if eligible else None,
      'complete_available_support':len(available)==len(row['supporting_facts']) if eligible else None,
      'claim_entailment_verified':False}

from copy import deepcopy
import pytest
from posttrain.rl.rerank_citations import RerankEnvironment,parse_citations,visible_passages,citation_plan,citation_diagnostics

class Tok:
 def encode(self,text,**kwargs):return list(text.encode())
 def decode(self,ids,**kwargs):return bytes(ids).decode()

def test_candidate_order_uses_only_visible_prefix_and_learned_scores():
 corpus=[{'title':'A','text':'shared a HIDDEN','doc_id':'A'},{'title':'B','text':'shared b','doc_id':'B'},{'title':'C','text':'shared c','doc_id':'C'}]
 prefixes=[{'title':p['title'],'text':'shared '+p['title'].lower()} for p in corpus]
 cfg={'k':2,'pool_k':3};calls=[]
 def score(pairs):
  calls.append(pairs);assert all('HIDDEN' not in p[1] for p in pairs);return [0.,1.,1.],{'input_lengths':[3]*3}
 env=RerankEnvironment(corpus,prefixes,Tok(),cfg,score);initial=env.pack('shared','shared','prefix',initial=True)
 assert env.pack('shared','shared','search_rerank',initial=True)==initial
 pool=env.pool('shared');ranked=env.ranked('shared','shared');assert [p['title'] for p in ranked]==pool[1:3]
 assert env.ranked('shared','shared')==ranked and len(calls)==1
 env.verify_rankings();record=next(iter(env.rankings.values()));record['candidate_titles'].reverse()
 with pytest.raises(ValueError,match='pool'):env.ranked('shared','shared')

def test_citation_pool_cannot_recover_hidden_truncated_observation_text(monkeypatch):
 tok=Tok();initial=[{'title':'A','text':'Alpha fact.'}];blob='<information>\nTitle: B\nBeta partial\n</information>\n'
 episode={'id':'q','prediction':'Alpha','observations':[{'used_titles':['B','C'],'used_ids':tok.encode(blob)}]}
 pool=visible_passages(tok,initial,episode);assert [p['title'] for p in pool]==['A','B'] and pool[1]['text']=='Beta partial'
 assert 'C' not in [p['title'] for p in pool]
 monkeypatch.setattr('posttrain.rl.rerank_citations._render_prompt',lambda a,b,text:text)
 plan=citation_plan(tok,'Which one?',episode,initial,{'max_context':4096,'citation_action_tokens':96})
 assert plan['existing_answer']=='Alpha' and all('gold' not in p for p in plan['passages'])
 assert parse_citations('<answer>P1,P2</answer>',['P1','P2'])['valid']
 assert not parse_citations('<answer>P3</answer>',['P1','P2'])['valid']
 assert not parse_citations('<answer>P1,P1</answer>',['P1','P2'])['valid']
 assert not parse_citations('<answer>P1,P2,P3</answer>',['P1','P2','P3'])['valid']
 row={'gold_titles':['A','B'],'paragraphs':[{'title':'A','sentences':['Alpha fact.']},{'title':'B','sentences':['Beta fact.']}],
 'supporting_facts':[{'title':'A','sent_id':0},{'title':'B','sent_id':0}]}
 diag=citation_diagnostics(row,plan,parse_citations('<answer>P1,P2</answer>',['P1','P2']))
 assert diag['gold_title_recall_proxy']==1 and diag['complete_support_proxy'] is False and not diag['claim_entailment_verified']

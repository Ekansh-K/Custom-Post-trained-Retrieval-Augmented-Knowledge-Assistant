"""Compare legacy prefixes with full-body windows without using answer labels."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

from posttrain.retrieve.bm25 import Bm25Index, tokenize
from posttrain.rl.evidence import STOPWORDS

ARMS = ('prefix', 'search_full', 'all_full')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def select_fresh(rows, excluded_ids, excluded_questions, count):
    """Select in source order, without inspecting answers or annotations."""
    from posttrain.eval.metrics import normalize_answer
    ids, questions = set(excluded_ids), set(excluded_questions)
    selected = []
    for row in rows:
        key = fingerprint(normalize_answer(row['question']))
        if row['id'] in ids or key in questions:
            continue
        selected.append(row)
        ids.add(row['id'])
        questions.add(key)
        if len(selected) == count:
            return selected
    raise ValueError('Insufficient unseen questions in pinned source')


class AccessEnvironment:
    """Keep BM25 top-k fixed; replace only the selected document's body text.

    Every window has at most the Qwen3.5 token count of that document's legacy
    prefix. The legacy text is a candidate and wins score ties. The selector
    accepts public question/query strings only, never answers or support labels.
    """

    def __init__(self, corpus, prefixes, tok, cfg, initial_cache=None):
        self.corpus, self.tok, self.cfg = corpus, tok, cfg
        self.docs = {p['title']: p for p in corpus}
        self.prefixes = {p['title']: {'title': p['title'], 'text': p['text']} for p in prefixes}
        if len(self.docs) != len(corpus) or set(self.docs) != set(self.prefixes):
            raise ValueError('Full documents and prefixes must have matching unique titles')
        self.order = {p['title']: i for i, p in enumerate(corpus)}
        self.index = Bm25Index(corpus)
        counts = Counter(t for p in corpus for t in set(tokenize(p['text'])))
        self.idf = {t: 1 + math.log((len(corpus) + 1) / (n + 1)) for t, n in counts.items()}
        self.cache = dict(initial_cache or {})
        self.tokens, self.selections = {}, {}

    def titles(self, query):
        if query not in self.cache:
            ranked = self.index.search(query, len(self.corpus))
            self.cache[query] = [t for t, _ in sorted(ranked, key=lambda x: (-x[1], self.order[x[0]]))[:self.cfg['k']]]
        return self.cache[query]

    def choose(self, title, question, query):
        key = fingerprint([title, question, query])
        if key in self.selections:
            return self.selections[key]
        prefix = self.prefixes[title]['text']
        budget = len(self.tok.encode(prefix, add_special_tokens=False))
        if title not in self.tokens:
            self.tokens[title] = self.tok.encode(self.docs[title]['text'], add_special_tokens=False)
        ids = self.tokens[title]
        terms = (set(tokenize(question)) | set(tokenize(query))) - STOPWORDS

        def score(text):
            return math.fsum(self.idf.get(t, 0) for t in sorted(terms & set(tokenize(text))))

        candidates = [(score(prefix), 1, 0, prefix, None)]
        if budget:
            starts = sorted(set(range(0, max(1, len(ids) - budget + 1), self.cfg['window_stride']))
                            | {max(0, len(ids) - budget)})
            for start in starts:
                text = self.tok.decode(ids[start:start + budget], skip_special_tokens=True)
                # Decode/encode need not preserve BPE token count at boundaries.
                while len(self.tok.encode(text, add_special_tokens=False)) > budget:
                    text = text[:-1]
                candidates.append((score(text), 0, -start, text, start))
        best = max(candidates, key=lambda x: x[:3])
        selected = {'title': title, 'text': best[3], 'start_token': best[4],
                    'legacy_selected': bool(best[1]), 'budget_tokens': budget,
                    'selected_tokens': len(self.tok.encode(best[3], add_special_tokens=False)),
                    'source_tokens': len(ids), 'overlap_idf': best[0]}
        self.selections[key] = selected
        return selected

    def pack(self, question, query, arm, *, initial=False):
        if arm not in ARMS:
            raise ValueError('Unknown evidence-access arm')
        use_full = arm == 'all_full' or (arm == 'search_full' and not initial)
        titles = self.titles(query)
        if not use_full:
            return [dict(self.prefixes[t]) for t in titles]
        return [{'title': t, 'text': self.choose(t, question, query)['text']} for t in titles]

    def verify_cache(self):
        for query, titles in self.cache.items():
            ranked = self.index.search(query, len(self.corpus))
            expected = [t for t, _ in sorted(ranked, key=lambda x: (-x[1], self.order[x[0]]))[:self.cfg['k']]]
            if titles != expected:
                raise ValueError('BM25 top-k or stable tie order differs')

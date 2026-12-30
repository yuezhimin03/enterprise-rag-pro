from __future__ import annotations
import math
from collections import Counter, defaultdict
from .tokenize import tokenize

class BM25Index:
    """From-scratch Okapi BM25 (k1=1.5, b=0.75) over an inverted index."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len: dict[str, int] = {}
        self.term_freqs: dict[str, Counter] = {}
        self.df: Counter = Counter()
        self.avgdl: float = 0.0
    def build(self, items: list[tuple[str, str]]) -> "BM25Index":
        self.doc_len, self.term_freqs, self.df = {}, {}, Counter()
        total = 0
        for cid, text in items:
            toks = tokenize(text)
            tf = Counter(toks)
            self.term_freqs[cid] = tf
            self.doc_len[cid] = len(toks)
            total += len(toks)
            for t in tf: self.df[t] += 1
        self.avgdl = total / len(items) if items else 0.0
        return self
    @property
    def n(self): return len(self.doc_len)
    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))
    def score(self, query: str, chunk_id: str) -> float:
        tf_map = self.term_freqs.get(chunk_id)
        if not tf_map: return 0.0
        dl = self.doc_len[chunk_id] or 1
        s = 0.0
        for term in set(tokenize(query)):
            tf = tf_map.get(term, 0)
            if not tf: continue
            denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s += self.idf(term) * tf * (self.k1 + 1) / denom
        return s
    def search(self, query: str, candidate_ids: list[str], top_k: int = 20) -> list[tuple[str, float]]:
        scored = [(cid, self.score(query, cid)) for cid in candidate_ids]
        scored = [(c, s) for c, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

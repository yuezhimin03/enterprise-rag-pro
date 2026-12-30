from __future__ import annotations
import re
from typing import Callable, Protocol, runtime_checkable
from .models import ScoredChunk
from .tokenize import token_set

@runtime_checkable
class Reranker(Protocol):
    """Pluggable reranker interface (e.g. a cross-encoder such as
    bge-reranker). Implement rerank() and inject into RAGPipeline."""
    name: str
    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...

class CrossFeatureReranker:
    """Offline cross-feature reranker: scores query×chunk interaction
    features that first-stage retrieval cannot see jointly:
      coverage      fraction of distinct query tokens present in chunk
      title_match   query tokens in document title
      heading_match query tokens in heading path
      phrase        longest exact CJK/latin substring of query in chunk
      bm25_norm / vector   normalised first-stage scores
    Weights are explicit and unit-tested; a real cross-encoder can replace
    this class via the Reranker protocol without touching the pipeline.
    """
    name = "cross-feature-offline"
    WEIGHTS = {"coverage": 0.45, "title_match": 0.15, "heading_match": 0.15,
               "phrase": 0.10, "bm25_norm": 0.10, "vector": 0.05}
    def rerank(self, query, candidates, top_k=5):
        if not candidates: return []
        q_tokens = token_set(query)
        max_bm25 = max((c.bm25_score for c in candidates), default=0) or 1.0
        q_compact = re.sub(r"\s+", "", query.lower())
        for c in candidates:
            body = token_set(c.chunk.text)
            title = token_set(c.chunk.title)
            heading = token_set(" ".join(c.chunk.heading_path))
            n = max(len(q_tokens), 1)
            feats = {
                "coverage": len(q_tokens & body) / n,
                "title_match": len(q_tokens & title) / n,
                "heading_match": len(q_tokens & heading) / n,
                "phrase": self._phrase_score(q_compact, c.chunk.text),
                "bm25_norm": c.bm25_score / max_bm25,
                "vector": max(c.vector_score, 0.0),
            }
            c.features = feats
            c.rerank_score = sum(self.WEIGHTS[k] * v for k, v in feats.items())
            c.score = c.rerank_score
        return sorted(candidates, key=lambda c: (-c.rerank_score, c.chunk.chunk_id))[:top_k]
    @staticmethod
    def _phrase_score(q_compact: str, text: str) -> float:
        t = re.sub(r"\s+", "", text.lower())
        if not q_compact: return 0.0
        # longest query substring (len>=3) appearing verbatim, normalised
        for length in range(min(len(q_compact), 12), 2, -1):
            for i in range(len(q_compact) - length + 1):
                if q_compact[i:i+length] in t:
                    return length / max(len(q_compact), 1)
        return 0.0

class CallableReranker:
    """Adapter for a real reranker callable: fn(query, [texts]) -> [scores]."""
    def __init__(self, fn: Callable[[str, list[str]], list[float]], name: str = "custom-reranker"):
        self._fn, self.name = fn, name
    def rerank(self, query, candidates, top_k=5):
        scores = self._fn(query, [c.chunk.text for c in candidates])
        if len(scores) != len(candidates):
            raise ValueError("reranker callable returned wrong length")
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s); c.score = float(s)
        return sorted(candidates, key=lambda c: -c.rerank_score)[:top_k]

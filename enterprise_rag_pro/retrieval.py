from __future__ import annotations
from .embeddings import cosine
from .index import IncrementalIndex
from .models import ScoredChunk, UserContext

def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """RRF: score(d) = sum over rankings of 1/(k + rank). Rank-based, so
    BM25 and cosine scales never need ad-hoc normalisation."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores

class HybridRetriever:
    """BM25 + vector retrieval with ACL pre-filtering and RRF fusion.

    ACL is applied FIRST: unauthorized chunks are removed from the
    candidate universe before either retriever runs, so they cannot leak
    via scores, counts, or later stages. This is the enterprise-critical
    difference from naive post-filtering.
    """
    def __init__(self, index: IncrementalIndex, rrf_k: int = 60, pool: int = 20):
        self.index, self.rrf_k, self.pool = index, rrf_k, pool
    def authorized_chunk_ids(self, user: UserContext) -> list[str]:
        return [cid for cid, c in self.index.chunks.items() if c.can_access(user)]
    def retrieve(self, query: str, user: UserContext, top_k: int = 10) -> list[ScoredChunk]:
        allowed = self.authorized_chunk_ids(user)
        if not allowed or not query.strip():
            return []
        bm25_hits = self.index.bm25.search(query, allowed, top_k=self.pool)
        qvec = self.index.embedder.embed(query)
        vec_scored = sorted(((cid, cosine(qvec, self.index.vectors[cid])) for cid in allowed),
                            key=lambda x: (-x[1], x[0]))
        vec_hits = [(c, s) for c, s in vec_scored[:self.pool] if s > 0]
        fused = reciprocal_rank_fusion([[c for c, _ in bm25_hits],
                                        [c for c, _ in vec_hits]], k=self.rrf_k)
        bm = dict(bm25_hits); vs = dict(vec_hits)
        results = [ScoredChunk(chunk=self.index.chunks[cid], score=rrf, rrf_score=rrf,
                               bm25_score=bm.get(cid, 0.0), vector_score=vs.get(cid, 0.0))
                   for cid, rrf in fused.items()]
        results.sort(key=lambda r: (-r.rrf_score, r.chunk.chunk_id))
        return results[:top_k]

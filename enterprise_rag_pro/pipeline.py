from __future__ import annotations
from dataclasses import dataclass
from .generation import ExtractiveGenerator, citation_coverage, default_generator, extract_citations
from .index import IncrementalIndex
from .models import Answer, ScoredChunk, UserContext
from .rerank import CrossFeatureReranker, Reranker
from .retrieval import HybridRetriever

REFUSAL_TEXT = "根据现有资料无法回答。知识库中没有找到足够相关的内容，建议补充资料或换个问法。"

@dataclass
class PipelineConfig:
    top_k: int = 5               # chunks kept after rerank
    pool_k: int = 10             # candidates from hybrid retrieval
    min_confidence: float = 0.20 # rerank-score threshold for refusal
    min_coverage: float = 0.15   # query-token coverage of best chunk
    min_citation_coverage: float = 0.5

class RAGPipeline:
    """retrieve (ACL pre-filter, BM25+vector, RRF) -> rerank ->
    confidence gate (refuse when low) -> generate with citations ->
    citation-coverage validation."""
    def __init__(self, index: IncrementalIndex, generator=None,
                 reranker: Reranker | None = None, config: PipelineConfig | None = None):
        self.index = index
        self.retriever = HybridRetriever(index)
        self.reranker = reranker or CrossFeatureReranker()
        self.generator = generator if generator is not None else default_generator()
        self.config = config or PipelineConfig()

    def search(self, query: str, user: UserContext, top_k: int | None = None) -> list[ScoredChunk]:
        candidates = self.retriever.retrieve(query, user, top_k=self.config.pool_k)
        return self.reranker.rerank(query, candidates, top_k=top_k or self.config.top_k)

    def ask(self, question: str, user: UserContext | None = None) -> Answer:
        user = user or UserContext()
        if not question or not question.strip():
            return Answer(question, REFUSAL_TEXT, True, 0.0, reason="empty question")
        ranked = self.search(question, user)
        if not ranked:
            return Answer(question, REFUSAL_TEXT, True, 0.0, reason="no authorized candidates")
        best = ranked[0]
        confidence = best.rerank_score
        coverage = best.features.get("coverage", 0.0)
        if confidence < self.config.min_confidence or coverage < self.config.min_coverage:
            return Answer(question, REFUSAL_TEXT, True, round(confidence, 4),
                          sources=[r.to_dict() for r in ranked],
                          reason=f"low confidence: rerank={confidence:.3f} coverage={coverage:.3f}")
        generator_name = getattr(self.generator, "name", "custom")
        try:
            text = self.generator.generate(question, ranked)
        except Exception:
            # Never fail the request because the LLM endpoint is down:
            # fall back to offline extractive generation.
            text = ExtractiveGenerator().generate(question, ranked)
            generator_name = "extractive-offline(fallback)"
        if "根据现有资料无法回答" in text and len(text) < 40:
            return Answer(question, REFUSAL_TEXT, True, round(confidence, 4),
                          sources=[r.to_dict() for r in ranked],
                          generator=generator_name, reason="generator refused")
        valid_ids = {r.chunk.chunk_id for r in ranked}
        cites = extract_citations(text, valid_ids)
        cov = citation_coverage(text, valid_ids)
        if cov < self.config.min_citation_coverage:
            # Repair: append the best source citation rather than shipping
            # an untraceable answer, and surface the low coverage honestly.
            if best.chunk.chunk_id not in cites:
                text = text.rstrip() + f"[{best.chunk.chunk_id}]"
                cites = extract_citations(text, valid_ids)
                cov = citation_coverage(text, valid_ids)
        return Answer(question, text, False, round(confidence, 4), citations=cites,
                      sources=[r.to_dict() for r in ranked], citation_coverage=round(cov, 4),
                      generator=generator_name)

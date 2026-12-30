"""enterprise-rag-pro: 企业知识库 RAG（个人项目，2026 届应届生）。

Hybrid retrieval (BM25 + pluggable embeddings, RRF fusion), cross-feature
reranking, ACL pre-filtering, citation-grounded generation with refusal,
incremental indexing, and a self-built evaluation harness. Zero-dependency
offline mode; DeepSeek via environment variables when configured.
"""
from .index import IncrementalIndex
from .models import Answer, Chunk, Document, UserContext
from .pipeline import PipelineConfig, RAGPipeline

__version__ = "0.1.0"
__all__ = ["IncrementalIndex", "RAGPipeline", "PipelineConfig",
           "Document", "Chunk", "Answer", "UserContext", "__version__"]

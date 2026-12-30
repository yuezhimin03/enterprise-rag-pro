from __future__ import annotations
import json
from pathlib import Path
from .bm25 import BM25Index
from .chunking import chunk_document, document_hash
from .embeddings import EmbeddingProvider, HashEmbedding
from .models import Chunk, Document

class IncrementalIndex:
    """Chunk store + vectors + BM25 with hash-based incremental rebuild.

    build(docs) compares each document's hash (content+ACL+title) with the
    manifest: unchanged documents keep their existing chunks/vectors (no
    re-chunking, no re-embedding), changed/new documents are rebuilt, and
    documents missing from the input are evicted. last_stats proves it.
    BM25 statistics are recomputed from stored chunks (cheap, in-memory);
    the expensive per-document work (chunk+embed) is what is skipped.
    """
    def __init__(self, embedder: EmbeddingProvider | None = None,
                 max_chars: int = 600, overlap_chars: int = 120):
        self.embedder = embedder or HashEmbedding()
        self.max_chars, self.overlap_chars = max_chars, overlap_chars
        self.chunks: dict[str, Chunk] = {}
        self.vectors: dict[str, list[float]] = {}
        self.manifest: dict[str, dict] = {}  # doc_id -> {hash, chunk_ids}
        self.bm25 = BM25Index()
        self.last_stats: dict = {}

    def build(self, docs: list[Document]) -> dict:
        stats = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0,
                 "rechunked_docs": 0, "reembedded_chunks": 0, "total_docs": len(docs)}
        seen = set()
        for doc in docs:
            seen.add(doc.doc_id)
            h = document_hash(doc)
            prev = self.manifest.get(doc.doc_id)
            if prev and prev["hash"] == h:
                stats["unchanged"] += 1
                continue
            if prev:
                stats["updated"] += 1
                for cid in prev["chunk_ids"]:
                    self.chunks.pop(cid, None); self.vectors.pop(cid, None)
            else:
                stats["added"] += 1
            chunks = chunk_document(doc, self.max_chars, self.overlap_chars)
            # embed heading+title+text so section context is searchable
            texts = [" ".join([c.title, *c.heading_path, c.text]) for c in chunks]
            for c, v in zip(chunks, self.embedder.embed_batch(texts)):
                self.chunks[c.chunk_id] = c; self.vectors[c.chunk_id] = v
            self.manifest[doc.doc_id] = {"hash": h, "chunk_ids": [c.chunk_id for c in chunks]}
            stats["rechunked_docs"] += 1
            stats["reembedded_chunks"] += len(chunks)
        for doc_id in list(self.manifest):
            if doc_id not in seen:
                for cid in self.manifest[doc_id]["chunk_ids"]:
                    self.chunks.pop(cid, None); self.vectors.pop(cid, None)
                del self.manifest[doc_id]; stats["removed"] += 1
        self._rebuild_bm25()
        stats["total_chunks"] = len(self.chunks)
        self.last_stats = stats
        return stats

    def _rebuild_bm25(self):
        self.bm25.build([(cid, " ".join([c.title, *c.heading_path, c.text]))
                         for cid, c in self.chunks.items()])

    def save(self, path: str | Path) -> None:
        data = {"manifest": self.manifest,
                "chunks": [c.to_dict() for c in self.chunks.values()],
                "vectors": self.vectors, "embedder": self.embedder.name}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, embedder=None) -> "IncrementalIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = cls(embedder=embedder)
        idx.manifest = data["manifest"]
        idx.chunks = {c["chunk_id"]: Chunk.from_dict(c) for c in data["chunks"]}
        idx.vectors = data["vectors"]
        idx._rebuild_bm25()
        return idx

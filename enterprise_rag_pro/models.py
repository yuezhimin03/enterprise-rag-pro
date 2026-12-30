from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass(frozen=True)
class UserContext:
    department: str = "综合"
    roles: tuple[str, ...] = ("employee",)
    user_id: str = "demo-user"
    def to_dict(self): return {"department": self.department, "roles": list(self.roles), "user_id": self.user_id}

@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source_path: str = ""
    department: str = "综合"
    allowed_departments: tuple[str, ...] = ()
    allowed_roles: tuple[str, ...] = ()
    visibility: str = "internal"  # public | internal | restricted
    metadata: dict[str, Any] = field(default_factory=dict)
    def can_access(self, user: UserContext) -> bool:
        """Document-level ACL. Checked BEFORE retrieval so unauthorized
        documents never enter the candidate set (not post-filtered)."""
        if self.visibility == "public":
            return True
        if not self.allowed_departments and not self.allowed_roles:
            return True  # internal, unrestricted within the company
        if user.department in self.allowed_departments:
            return True
        if set(user.roles) & set(self.allowed_roles):
            return True
        return False

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading_path: tuple[str, ...]
    text: str
    ordinal: int
    department: str = "综合"
    allowed_departments: tuple[str, ...] = ()
    allowed_roles: tuple[str, ...] = ()
    visibility: str = "internal"
    def can_access(self, user: UserContext) -> bool:
        # Reuse Document logic via a lightweight shim
        return Document(self.doc_id, self.title, "", department=self.department,
                        allowed_departments=self.allowed_departments,
                        allowed_roles=self.allowed_roles,
                        visibility=self.visibility).can_access(user)
    def to_dict(self):
        d = asdict(self); d["heading_path"] = list(self.heading_path)
        d["allowed_departments"] = list(self.allowed_departments)
        d["allowed_roles"] = list(self.allowed_roles); return d
    @classmethod
    def from_dict(cls, d):
        return cls(chunk_id=d["chunk_id"], doc_id=d["doc_id"], title=d["title"],
                   heading_path=tuple(d.get("heading_path", [])), text=d["text"],
                   ordinal=d["ordinal"], department=d.get("department", "综合"),
                   allowed_departments=tuple(d.get("allowed_departments", [])),
                   allowed_roles=tuple(d.get("allowed_roles", [])),
                   visibility=d.get("visibility", "internal"))

@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    def to_dict(self):
        return {"chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id,
                "title": self.chunk.title, "heading_path": list(self.chunk.heading_path),
                "department": self.chunk.department, "text": self.chunk.text,
                "score": round(self.score, 6), "bm25_score": round(self.bm25_score, 6),
                "vector_score": round(self.vector_score, 6),
                "rrf_score": round(self.rrf_score, 6),
                "rerank_score": round(self.rerank_score, 6),
                "features": {k: round(v, 4) for k, v in self.features.items()}}

@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    confidence: float
    citations: list[str] = field(default_factory=list)  # chunk_ids
    sources: list[dict] = field(default_factory=list)
    citation_coverage: float = 0.0
    generator: str = "extractive-offline"
    reason: str = ""
    def to_dict(self): return asdict(self)

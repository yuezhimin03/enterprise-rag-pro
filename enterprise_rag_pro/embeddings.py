from __future__ import annotations
import hashlib, math
from collections import Counter
from typing import Callable, Protocol, runtime_checkable
from .tokenize import tokenize

@runtime_checkable
class EmbeddingProvider(Protocol):
    """Pluggable embedding interface. Swap in a real semantic model
    (e.g. bge / text-embedding-*) by implementing embed() + name/dim;
    the rest of the pipeline is unchanged."""
    name: str
    dim: int
    def embed(self, text: str) -> list[float]: ...
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

class HashEmbedding:
    """Deterministic hashing-trick vector baseline.

    IMPORTANT (honest labelling): this is NOT a semantic embedding. It is a
    lexical feature-hashing baseline so the project runs fully offline with
    zero dependencies. Similar texts score high only when they share tokens.
    For production semantics, plug a real model via EmbeddingProvider.
    """
    name = "hash-lexical-baseline(non-semantic)"
    def __init__(self, dim: int = 256):
        self.dim = dim
    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok, cnt in Counter(tokenize(text)).items():
            h = hashlib.sha256(tok.encode()).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log(cnt))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]

class CallableEmbedding:
    """Adapter for any real embedding callable, e.g. an API client:
        CallableEmbedding(lambda texts: client.embed(texts), dim=1024, name="bge-m3")
    The callable receives a list of texts and returns a list of vectors."""
    def __init__(self, fn: Callable[[list[str]], list[list[float]]], dim: int, name: str = "custom"):
        self._fn, self.dim, self.name = fn, dim, name
    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts):
        out = self._fn(list(texts))
        if len(out) != len(texts) or any(len(v) != self.dim for v in out):
            raise ValueError("embedding callable returned wrong shape")
        result = []
        for v in out:
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            result.append([x / norm for x in v])
        return result

def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector dimension mismatch")
    return sum(x * y for x, y in zip(a, b))  # inputs are L2-normalised

from __future__ import annotations
import json, os, re, urllib.request, urllib.error
from .models import ScoredChunk
from .tokenize import token_set

PROMPT_TEMPLATE = """你是企业知识库助手。只能依据下面给定的资料片段回答问题，禁止编造资料之外的信息。
要求：
1. 每个事实性句子末尾必须标注来源引用，格式为 [chunk_id]，chunk_id 必须来自资料片段的编号。
2. 如果资料不足以回答，直接回复：根据现有资料无法回答。
3. 回答简洁，使用与问题相同的语言。

资料片段：
{context}

问题：{question}
回答："""

def build_prompt(question: str, sources: list[ScoredChunk]) -> str:
    ctx = "\n\n".join(f"[{s.chunk.chunk_id}] 《{s.chunk.title}》{' > '.join(s.chunk.heading_path)}\n{s.chunk.text}"
                      for s in sources)
    return PROMPT_TEMPLATE.format(context=ctx, question=question)

_CITE = re.compile(r"\[([^\[\]]+#[^\[\]]+)\]")
_SENT = re.compile(r"[^。！？.!?\n]+[。！？.!?]?")

def extract_citations(answer: str, valid_ids: set[str] | None = None) -> list[str]:
    cites = _CITE.findall(answer or "")
    if valid_ids is not None:
        cites = [c for c in cites if c in valid_ids]
    return list(dict.fromkeys(cites))

def citation_coverage(answer: str, valid_ids: set[str] | None = None) -> float:
    """Fraction of substantive sentences carrying at least one (valid) citation."""
    # normalise "sentence。[cite]" -> "sentence[cite]。" so the citation
    # is attributed to the sentence it supports
    answer = re.sub(r"([。！？.!?])(\[[^\[\]]+#[^\[\]]+\])", r"\2\1", answer or "")
    sentences = [s.strip() for s in _SENT.findall(answer) if len(s.strip()) >= 4]
    # drop a trailing fragment that is only a citation
    sentences = [s for s in sentences if _CITE.sub("", s).strip(" 。！？.!?")]
    if not sentences:
        return 0.0
    covered = 0
    for s in sentences:
        cites = _CITE.findall(s)
        if cites and (valid_ids is None or any(c in valid_ids for c in cites)):
            covered += 1
    return covered / len(sentences)

class ExtractiveGenerator:
    """Offline extractive generation: selects the most query-relevant
    sentences verbatim from retrieved chunks and attaches chunk citations.
    No API key needed; answers are traceable by construction."""
    name = "extractive-offline"
    def generate(self, question: str, sources: list[ScoredChunk]) -> str:
        q = token_set(question)
        picked: list[tuple[float, str, str]] = []
        for s in sources[:3]:
            sentences = [x.strip() for x in re.split(r"(?<=[。！？.!?])\s*", s.chunk.text) if len(x.strip()) >= 6]
            for sent in sentences:
                overlap = len(q & token_set(sent)) / max(len(q), 1)
                if overlap > 0:
                    picked.append((overlap, sent, s.chunk.chunk_id))
        picked.sort(key=lambda x: -x[0])
        chosen, seen = [], set()
        for _, sent, cid in picked:
            if sent in seen: continue
            seen.add(sent)
            chosen.append(f"{sent.rstrip('。！？.!?')}[{cid}]。")
            if len(chosen) >= 3: break
        if not chosen and sources:
            s = sources[0]
            first = re.split(r"(?<=[。！？.!?])\s*", s.chunk.text.strip())[0]
            chosen = [f"{first.rstrip('。！？.!?')}[{s.chunk.chunk_id}]。"]
        return "".join(chosen)

class DeepSeekGenerator:
    """DeepSeek via OpenAI-compatible /chat/completions.

    Credentials come ONLY from environment variables:
      DEEPSEEK_API_KEY (required), DEEPSEEK_MODEL (default deepseek-flash),
      DEEPSEEK_BASE_URL (default https://api.deepseek.com).
    No key is ever hard-coded, logged, or written to disk by this code.
    """
    name = "deepseek"
    def __init__(self, timeout: float = 30.0):
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        self.base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.timeout = timeout
    @property
    def available(self) -> bool:
        return bool(self.api_key)
    def generate(self, question: str, sources: list[ScoredChunk]) -> str:
        if not self.available:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": build_prompt(question, sources)}],
            "temperature": 0.2,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"DeepSeek request failed: {type(e).__name__}") from e
        return data["choices"][0]["message"]["content"].strip()

def default_generator(prefer_deepseek: bool = True):
    """DeepSeek when a key is configured, otherwise offline extractive."""
    if prefer_deepseek:
        ds = DeepSeekGenerator()
        if ds.available:
            return ds
    return ExtractiveGenerator()

from __future__ import annotations
import hashlib, re
from pathlib import Path
from .models import Document, Chunk

def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Minimal YAML-like frontmatter: key: value, lists as [a, b] or a,b."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    raw, body = text[3:end], text[end+4:].lstrip("\n")
    meta: dict = {}
    for line in raw.splitlines():
        if ":" not in line or not line.strip():
            continue
        k, v = line.split(":", 1); k, v = k.strip(), v.strip()
        if v.startswith("[") and v.endswith("]"):
            meta[k] = [x.strip() for x in v[1:-1].split(",") if x.strip()]
        else:
            meta[k] = v
    return meta, body

def _as_tuple(v) -> tuple[str, ...]:
    if v is None: return ()
    if isinstance(v, (list, tuple)): return tuple(str(x) for x in v)
    return tuple(x.strip() for x in str(v).split(",") if x.strip())

def load_document(path: str | Path) -> Document:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    title = meta.get("title") or _first_heading(body) or p.stem
    return Document(doc_id=meta.get("doc_id") or p.stem, title=title, content=body,
                    source_path=str(p), department=meta.get("department", "综合"),
                    allowed_departments=_as_tuple(meta.get("allowed_departments")),
                    allowed_roles=_as_tuple(meta.get("allowed_roles")),
                    visibility=meta.get("visibility", "internal"), metadata=meta)

def _first_heading(body: str) -> str | None:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None

def load_directory(directory: str | Path) -> list[Document]:
    d = Path(directory)
    docs = [load_document(p) for p in sorted(d.rglob("*")) if p.suffix.lower() in {".md", ".txt"} and p.is_file()]
    ids = [x.doc_id for x in docs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate doc_id in {directory}: {sorted(ids)}")
    return docs

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

def chunk_document(doc: Document, max_chars: int = 600, overlap_chars: int = 120) -> list[Chunk]:
    """Heading-hierarchy-aware chunking.

    - Tracks the heading stack (# > ## > ###) so every chunk carries its
      heading_path for citation display and rerank features.
    - A heading boundary always starts a new chunk (sections never bleed
      into each other).
    - Within a section, paragraphs are packed up to max_chars; oversized
      paragraphs are window-split with overlap_chars of overlap so facts
      straddling a boundary remain retrievable.
    """
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("require 0 <= overlap_chars < max_chars")
    sections: list[tuple[tuple[str, ...], list[str]]] = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []
    def flush():
        if any(p.strip() for p in current):
            sections.append((tuple(t for _, t in stack), list(current)))
    for line in doc.content.splitlines():
        m = _HEADING.match(line)
        if m:
            flush(); current = []
            level, title = len(m.group(1)), m.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            current.append(line)
    flush()
    if not sections and doc.content.strip():
        sections = [((), [doc.content])]

    pieces: list[tuple[tuple[str, ...], str]] = []
    for heading_path, lines in sections:
        paras = [p.strip() for p in "\n".join(lines).split("\n\n") if p.strip()]
        buf = ""
        for para in paras:
            if len(para) > max_chars:
                if buf: pieces.append((heading_path, buf)); buf = ""
                step = max_chars - overlap_chars
                for i in range(0, len(para), step):
                    pieces.append((heading_path, para[i:i+max_chars]))
                    if i + max_chars >= len(para): break
                continue
            if buf and len(buf) + 2 + len(para) > max_chars:
                pieces.append((heading_path, buf))
                # carry overlap tail of previous piece into the next one
                tail = buf[-overlap_chars:] if overlap_chars else ""
                buf = (tail + "\n" + para) if tail else para
            else:
                buf = (buf + "\n\n" + para) if buf else para
        if buf.strip():
            pieces.append((heading_path, buf.strip()))

    chunks = []
    for i, (hp, text) in enumerate(pieces):
        digest = hashlib.sha256(f"{doc.doc_id}:{i}:{text}".encode()).hexdigest()[:8]
        chunks.append(Chunk(chunk_id=f"{doc.doc_id}#{i}-{digest}", doc_id=doc.doc_id,
                            title=doc.title, heading_path=hp, text=text, ordinal=i,
                            department=doc.department,
                            allowed_departments=doc.allowed_departments,
                            allowed_roles=doc.allowed_roles, visibility=doc.visibility))
    return chunks

def document_hash(doc: Document) -> str:
    """Hash over everything that affects indexing (content + ACL + title)."""
    payload = "\x00".join([doc.title, doc.content, doc.department, doc.visibility,
                           ",".join(doc.allowed_departments), ",".join(doc.allowed_roles)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

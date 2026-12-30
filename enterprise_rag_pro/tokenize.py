from __future__ import annotations
import re
_LATIN = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")
_CJK = re.compile(r"[\u4e00-\u9fff]+")
STOPWORDS = set("的了是在和与或及对为有被把将从到中上一个我们你们他们这那请问如何什么怎么哪些是否可以需要进行通过使用".split()) | {
    "the","a","an","is","are","how","what","when","where","which","can","i","to","of","in","for","and","or"}
# single-char stopwords above split() trick does not split chars; add explicitly:
STOPWORDS |= set("的了是在和与或及对为有被把将从到中上请问么什怎哪否可需进通使")

def tokenize(text: str) -> list[str]:
    """Latin words + CJK unigrams & bigrams. Deterministic, zero-dependency.
    Bigrams give Chinese phrase discrimination without a segmenter dictionary."""
    text = (text or "").lower()
    tokens: list[str] = []
    for m in _LATIN.finditer(text):
        t = m.group(0).strip(".-_")
        if t and t not in STOPWORDS:
            tokens.append(t)
    for m in _CJK.finditer(text):
        s = m.group(0)
        for ch in s:
            if ch not in STOPWORDS:
                tokens.append(ch)
        for i in range(len(s) - 1):
            bg = s[i:i+2]
            if bg not in STOPWORDS:
                tokens.append(bg)
    return tokens

def token_set(text: str) -> set[str]:
    return set(tokenize(text))

"""Grounded answers with checked citations.

answer(): extractive. Picks the best sentences from the top reranked paragraphs and tags each with its
paragraph's citation, or declines when the best paragraph scores below a threshold.

check_citation(): the gate any answer (extractive or written by an LLM) must pass before it is shown. A sentence
passes only if its cited paragraph was retrieved for this question, every number in the sentence appears in that
paragraph, and most of its content words do too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..rag.index import tokenize
from .index import RegIndex

NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")


@dataclass
class Claim:
    text: str
    cite: str          # chunk_id
    ok: bool = True
    why: str = ""


@dataclass
class Answer:
    question: str
    claims: list[Claim] = field(default_factory=list)
    declined: bool = False
    retrieved: list[str] = field(default_factory=list)

    def render(self, index: RegIndex | None = None) -> str:
        if self.declined:
            return "I couldn't find this in the regulations I search (E, F, V, X, Z). Please check with compliance."
        by_id = {c.chunk_id: c for c in index.chunks} if index else {}
        return "\n".join(f"{c.text} [{by_id[c.cite].cite if c.cite in by_id else c.cite}]" for c in self.claims if c.ok)


def _nums(s):
    return {n.replace(",", "").rstrip(".").lstrip("$") for n in NUM.findall(s)}


def check_citation(claim: Claim, chunk_text: str | None, retrieved: set[str], min_overlap: float = 0.7) -> Claim:
    if chunk_text is None or claim.cite not in retrieved:
        claim.ok, claim.why = False, "cited paragraph was not retrieved for this question"
        return claim
    missing = _nums(claim.text) - _nums(chunk_text)
    if missing:
        claim.ok, claim.why = False, f"numbers not in the cited paragraph: {sorted(missing)}"
        return claim
    words = set(tokenize(claim.text))
    have = set(tokenize(chunk_text))
    if words and len(words & have) / len(words) < min_overlap:
        claim.ok, claim.why = False, f"only {len(words & have)}/{len(words)} content words found in the cited paragraph"
        return claim
    claim.ok, claim.why = True, ""
    return claim


def _best_sentences(q, text, n):
    qs = set(tokenize(q))
    sents = [s.strip() for s in SENT.split(text) if len(s.split()) >= 6]
    ranked = sorted(sents, key=lambda s: -len(qs & set(tokenize(s))) / (1 + len(tokenize(s)) ** 0.5))
    return ranked[:n]


def answer(index: RegIndex, q: str, k: int = 5, decline_below: float = -2.0, rerank: bool = True,
           mode: str = "hybrid") -> Answer:
    hits = index.search(q, k=k, mode=mode, rerank=rerank)
    ans = Answer(q, retrieved=[h.chunk.chunk_id for h in hits])
    if not hits or (rerank and hits[0].score < decline_below):
        ans.declined = True
        return ans
    top = hits[0].score
    for h in hits[:2]:
        if h.rank > 1 and rerank and h.score < top - 3:
            break
        for s in _best_sentences(q, h.chunk.text, 2 if h.rank == 1 else 1):
            ans.claims.append(Claim(s, h.chunk.chunk_id))
    by_id = {c.chunk_id: c for c in index.chunks}
    for c in ans.claims:
        check_citation(c, by_id.get(c.cite, None) and by_id[c.cite].text, set(ans.retrieved))
    return ans

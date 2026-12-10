"""Verifier agent: checks every answer sentence against the evidence it cites.

- KB citations: the sentence's content words must be mostly present in the cited chunk.
- Tool citations: every identifier and number in the sentence must appear in the tool output.
Unsupported sentences are removed and reported, so a hallucinated claim never reaches the user.
"""
from __future__ import annotations

import re

from ..rag.index import tokenize
from .types import Answer, Evidence

CANNED = {
    "I can't do that directly: the copilot only reads and drafts, and a human approves every message to a consumer and every status change.",
    "I couldn't find this in the knowledge base or the ticket data, so I won't guess.",
    "Try rephrasing, or ask a teammate who owns this area.",
    "I can draft an escalation for this complaint once you approve it (run with --allow-writes).",
}

TAG = re.compile(r"\[(E\d+)\]")
ANCHOR = re.compile(r"\b(?:[A-Z]{1,3}-\d+|\d+(?:\.\d+)*)\b")
SPLIT = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z\"])|\n+")


def split_sentences(line: str) -> list[str]:
    """Sentence split that never splits inside a quoted excerpt."""
    out, buf, in_quote = [], "", False
    parts = re.split(r"(\s+)", line)
    for i, p in enumerate(parts):
        buf += p
        in_quote ^= p.count('"') % 2 == 1
        nxt = parts[i + 2] if i + 2 < len(parts) else ""
        if not in_quote and re.search(r"[.!?\]]$", p) and nxt[:1].isupper() or (not in_quote and nxt[:1] == '"' and re.search(r"[.!?\]]$", p)):
            out.append(buf.strip()); buf = ""
    if buf.strip():
        out.append(buf.strip())
    return [x for x in out if x]


NUM_UNIT = re.compile(r"\b(\d+(?:\.\d+)?)\s*(%|percent|[A-Za-z]+)?")
NAME = re.compile(r"\b[A-Z][a-z]+(?: (?:and )?[A-Z][a-z]+)+\b")
EV_SENT = re.compile(r"(?<=[.!?])\s+")


def _anchors(body: str) -> set[str]:
    """Claims that must match exactly: a number with its unit ("10 business", "6 percent") and multi-word names."""
    out = set()
    for n, unit in NUM_UNIT.findall(body):
        out.add(f"{n} {unit.lower()}".strip() if unit else n)
    out |= {m.lower() for m in NAME.findall(body) if len(m.split()) >= 2}
    return out


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("%", " percent").replace("{", "").replace("}", "")).lower()


def support(sentence: str, evs: list[Evidence]) -> float:
    body = TAG.sub("", sentence)
    if not evs:
        return 0.0
    text = " ".join(e.text for e in evs)
    if any(e.kind == "tool" for e in evs):
        anchors = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?%?|\b[A-Z]{1,3}-\d+\b", body))
        names = {m for m in NAME.findall(body) if len(m.split()) >= 2}
        if anchors or names:
            toks = set(re.findall(r"\d{4}-\d{2}-\d{2}|\d+(?:\.\d+)?%?|[A-Z]{1,3}-\d+", text.replace('%"', '"')))
            toks |= {t + "%" for t in toks}
            ok = all(a in toks for a in anchors) and all(n.lower() in text.lower() for n in names)
            return 1.0 if ok else 0.0  # every number, date, ID and name must come from the tool output
    st = set(tokenize(body))
    if not st:
        return 1.0
    lex = len(st & set(tokenize(text))) / len(st)
    if any(e.kind == "kb" for e in evs):
        # Exact-claim check against the best-matching evidence sentence (+/- 1 sentence of context),
        # so a swapped number or team name cannot borrow support from elsewhere in the chunk.
        sents = [x for e in evs for x in EV_SENT.split(e.text)]
        anchors = _anchors(body.replace("%", " percent"))
        anchor_toks = set(tokenize(" ".join(anchors)))
        scores = [len((st - anchor_toks) & set(tokenize(x))) for x in sents]
        best = max(scores)
        headers = [e.text.split(". ", 1)[0] for e in evs]  # section titles give context to every sentence under them
        window = _norm(" ".join(headers + [x for x, sc in zip(sents, scores) if sc == best]))
        if anchors and not all(a in window for a in anchors):
            lex = min(lex, 0.5)
    return lex


class Verifier:
    def __init__(self, threshold: float = 0.6, enforce: bool = True):
        self.threshold, self.enforce = threshold, enforce

    def run(self, answer: Answer, evidence: list[Evidence]) -> Answer:
        if answer.refused and not TAG.search(answer.text):
            answer.groundedness = 1.0
            return answer
        by_id = {e.eid: e for e in evidence}
        removed, scores, out_lines = [], [], []
        for line in answer.text.split("\n"):
            line_tags = TAG.findall(line)  # a quoted multi-sentence line shares its tags
            kept_here = []
            for sent in split_sentences(line):
                tags = TAG.findall(sent) or line_tags
                evs = [by_id[t] for t in tags if t in by_id]
                is_meta = sent in CANNED  # only the offline backend's fixed sentences are exempt; anything else is checked
                s = 1.0 if is_meta else (support(sent, evs) if evs else 0.0)
                scores.append(s >= self.threshold)
                if s >= self.threshold or not self.enforce:
                    kept_here.append(sent)
                else:
                    removed.append(sent)
            if kept_here:
                out_lines.append(" ".join(kept_here))
        answer.groundedness = sum(scores) / len(scores) if scores else 1.0
        answer.removed_sentences = removed
        answer.text = "\n".join(out_lines)
        return answer

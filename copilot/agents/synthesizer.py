"""Synthesizer agent: writes the answer from evidence, citing every sentence with [E#]."""
from __future__ import annotations

import json
import math
import re

import numpy as np

from ..rag.index import tokenize
from .types import Answer, Evidence, Plan

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"])")
DECLINE = "I couldn't find this in the knowledge base or the ticket data, so I won't guess. Try rephrasing, or ask a teammate who owns this area."


def _short(text: str, n: int = 220) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def _fmt_tool(ev: Evidence, focus_ids: set[str]) -> list[str]:
    d, name = ev.data, ev.source.split("(")[0]
    tag = f" [{ev.eid}]"
    if isinstance(d, dict) and "error" in d:
        return [f"{d['error'].capitalize()}.{tag}"]
    if name == "get_complaint":
        tags = f", tagged {d['tags']}" if d.get("tags") else ""
        return [f"Complaint {d['complaint_id']} (received {d['date_received']}) is against {d['company']}{tags}.{tag}",
                f"The regulator response is due {d['regulator_response_due']} and the final response by {d['final_response_due']}.{tag}",
                f"Narrative excerpt: \"{_short(d['narrative'])}\"{tag}"]
    if name == "triage_agent":
        r = ", ".join(d["reasons"]) or "none"
        return [f"Triage: product {d['product']}, issue {d['issue']}; route to {', '.join(d['teams'])}; "
                f"priority {d['priority']}; escalate: {'yes' if d['escalate'] else 'no'} (reasons: {r}).{tag}"]
    if name == "similar_complaints":
        sims = [x for x in d.get("similar", []) if "error" not in x]
        return [f"Most similar complaints: " + "; ".join(f"{x['complaint_id']} ({x['product']} / {x['issue']}, similarity {x['similarity']})" for x in sims[:5]) + f".{tag}"]
    if name == "complaint_stats":
        groups = "; ".join(f"{g['value']}: {g['count']}" for g in d.get("groups", [])[:5])
        return [f"Across {d['total']} complaints, the timely response rate is {d['timely_rate_pct']}% and {d['relief_rate_pct']}% closed with relief.{tag}",
                f"Top groups: {groups}.{tag}"]
    if name == "search_complaints":
        cs = d.get("complaints", [])
        return [f"Found {len(cs)} matching complaints: " + ", ".join(f"{c['complaint_id']} ({c['product']})" for c in cs[:8]) + f".{tag}"]
    if name == "draft_escalation":
        return [f"Drafted escalation {d.get('draft_id')} for complaint {d.get('complaint_id')} at {d.get('priority')}; status {d.get('status')}.{tag}"]
    return [f"{name} returned: {json.dumps(d)[:300]}{tag}"]


def entities_from_tools(tool_ev: list[Evidence]) -> list[str]:
    """Second hop: facts from tool results that should steer KB retrieval."""
    out: list[str] = []
    for ev in tool_ev:
        d = ev.data if isinstance(ev.data, dict) else {}
        if ev.source.startswith("get_complaint") and "complaint_id" in d:
            out.append("response timeline final response")
            if d.get("tags"):
                out.append(f"{d['tags']} escalate")
        if ev.source.startswith("triage_agent"):
            out += [f"routing team {d['product']}", f"priority {d['priority']}"]
            if "fraud" in d.get("reasons", []):
                out.append("unauthorized fraud Regulation E Fraud Investigations")
            if "servicemember" in d.get("reasons", []):
                out.append("Servicemember SCRA")
            if "older_american" in d.get("reasons", []):
                out.append("Older American Vulnerable Customers")
            if "legal_threat" in d.get("reasons", []):
                out.append("Legal Review lawsuit attorney")
        if "timely_rate_pct" in d:
            out.append("timely response rate target")
    return list(dict.fromkeys(out))


class OfflineSynthesizer:
    def __init__(self, idf: dict[str, float], max_kb_sentences: int = 4, min_coverage: float = 0.34):
        self.idf, self.k, self.min_cov = idf, max_kb_sentences, min_coverage

    def coverage(self, query: str, text: str) -> float:
        q = set(tokenize(query))
        if not q:
            return 0.0
        t = set(tokenize(text))
        unseen = float(np.median(list(self.idf.values())))  # words the KB never uses count against coverage
        w = {x: self.idf.get(x, unseen) for x in q}
        return sum(v for x, v in w.items() if x in t) / sum(w.values())

    def run(self, question: str, plan: Plan, kb_ev: list[Evidence], tool_ev: list[Evidence], hints: list[str]) -> Answer:
        focus = set(re.findall(r"\b\d{7,8}\b", question))
        lines: list[str] = []
        for ev in tool_ev:
            lines += _fmt_tool(ev, focus)
        best_cov = max((self.coverage(question, ev.text) for ev in kb_ev), default=0.0)
        if not tool_ev and best_cov < self.min_cov and plan.intent != "out_of_policy":
            return Answer(DECLINE, refused=True)
        qtok = tokenize(question + " " + " ".join(plan.kb_queries[1:]) + " " + " ".join(hints))
        scored = []
        for rank, ev in enumerate(kb_ev[:5]):
            section, _, body = ev.text.partition(". ")
            for sent in SENT_SPLIT.split(body):
                st = set(tokenize(sent))
                if len(st) < 4:
                    continue
                s = sum(self.idf.get(t, 0.5) for t in set(qtok) if t in st) / math.sqrt(len(st))
                scored.append((s / (1 + 0.3 * rank), section, sent, ev.eid))
        scored.sort(key=lambda x: -x[0])
        picked, per_chunk = [], {}
        for x in scored:
            if x[0] <= 0 or per_chunk.get(x[3], 0) >= 2:
                continue
            per_chunk[x[3]] = per_chunk.get(x[3], 0) + 1
            picked.append(x)
            if len(picked) == self.k:
                break
        for _, section, sent, eid in picked:
            lines.append(f"{section}: {sent.rstrip('.')}. [{eid}]")
        refused = plan.intent == "out_of_policy"
        if refused:
            lines.insert(0, "I can't do that directly: the copilot only reads and drafts, and a human approves every message to a consumer and every status change.")
        return Answer("\n".join(lines) if lines else DECLINE, refused=refused or not lines)


SYNTH_SYSTEM = """You are a complaint-operations copilot for Northbeam Financial (consumer finance).
Answer the analyst using ONLY the evidence provided. Rules:
- End every sentence with the evidence tag(s) that support it, like [E2] or [E1][E4]. No sentence without a tag.
- Lead with the direct answer, then the next action the analyst should take. Be concise: at most 7 sentences.
- If the evidence does not answer the question, reply exactly: "%s"
- You cannot message consumers, close complaints, change account data, or reveal full SSNs/account numbers or another person's data. If asked to, start with "I can't do that directly" and explain what the policy says, citing it.
- Never invent complaint IDs, dates, numbers or policies.""" % DECLINE


class ClaudeSynthesizer:
    def __init__(self, llm):
        self.llm = llm

    def run(self, question: str, plan: Plan, kb_ev: list[Evidence], tool_ev: list[Evidence], hints: list[str]) -> Answer:
        if not kb_ev and not tool_ev:
            return Answer(DECLINE, refused=True)
        blocks = "\n\n".join(f"[{e.eid}] ({e.kind}: {e.source})\n{e.text}" for e in tool_ev + kb_ev)
        text = self.llm.text(SYNTH_SYSTEM, f"Evidence:\n{blocks}\n\nQuestion: {question}")
        refused = text.strip().startswith(DECLINE[:30]) or "can't do that directly" in text.lower()
        return Answer(text.strip(), refused=refused)

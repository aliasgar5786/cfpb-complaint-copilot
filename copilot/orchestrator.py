"""Orchestrator: Planner -> (Tool agent via MCP) -> Retriever (second hop) -> Synthesizer -> Verifier.

    async with Copilot(Settings()) as cp:
        result = await cp.ask("Customer C-1007 keeps hitting EF-2040. What should I do?")
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field

from .agents.planner import ClaudePlanner, OfflinePlanner
from .agents.retriever import RetrieverAgent
from .agents.synthesizer import ClaudeSynthesizer, OfflineSynthesizer, entities_from_tools
from .agents.tool_agent import MCPToolAgent
from .agents.types import Answer, Evidence, Plan, ToolCall, TraceStep
from .agents.verifier import TAG, Verifier
from .config import KB_DIR, Settings
from .rag.index import Retriever
from .rag.ingest import load_corpus
from .triage import BaselineTriage, ClaudeTriage, load_rows


def policy_text(chunks) -> str:
    """Routing + escalation policy chunks, given to the Claude triage agent as context."""
    return "\n".join(f"[{c.cite}] {c.text}" for c in chunks if c.doc_id in ("KB-202", "KB-203"))


@dataclass
class Result:
    question: str
    answer: Answer
    plan: Plan
    evidence: list[Evidence]
    trace: list[TraceStep] = field(default_factory=list)

    @property
    def rendered(self) -> str:
        by_id = {e.eid: e.source for e in self.evidence}
        return TAG.sub(lambda m: f"[{by_id.get(m.group(1), m.group(1))}]", self.answer.text)

    @property
    def latency_ms(self) -> float:
        return sum(s.ms for s in self.trace)


class Copilot:
    def __init__(self, settings: Settings | None = None, rewrite: bool = True, second_hop: bool = True,
                 allow_writes: bool = False, chunks=None):
        self.s = settings or Settings()
        self.second_hop, self.allow_writes = second_hop, allow_writes
        chunks = chunks if chunks is not None else load_corpus(KB_DIR)
        self.index = Retriever(chunks, self.s.retriever)
        self.retriever = RetrieverAgent(self.index, self.s.top_k)
        self.tools = MCPToolAgent()
        self.verifier = Verifier(enforce=self.s.use_verifier)
        train = load_rows("train")
        if self.s.backend == "claude":
            from .llm import ClaudeLLM
            self.llm = ClaudeLLM(self.s.model)
            self.planner, self.synth = ClaudePlanner(self.llm), ClaudeSynthesizer(self.llm)
            self.triager = ClaudeTriage(self.llm, policy_text(chunks), train)
        else:
            self.llm = None
            self.planner = OfflinePlanner(rewrite=rewrite)
            self.synth = OfflineSynthesizer(self.index.bm25.idf)
            self.triager = BaselineTriage(train)

    async def __aenter__(self):
        await self.tools.__aenter__()
        return self

    async def __aexit__(self, *exc):
        await self.tools.__aexit__(*exc)

    async def ask(self, question: str) -> Result:
        trace: list[TraceStep] = []

        def step(agent, t0, **detail):
            trace.append(TraceStep(agent, round((time.perf_counter() - t0) * 1000, 2), detail))

        t = time.perf_counter()
        plan = await asyncio.to_thread(self.planner.plan, question, self.tools.specs)
        step("planner", t, intent=plan.intent, tools=[c.name for c in plan.tool_calls], kb_queries=plan.kb_queries)

        t = time.perf_counter()
        tool_ev = await self.tools.run(plan.tool_calls, start=1)
        step("tool_agent", t, calls=[e.source for e in tool_ev])

        if plan.triage:
            comp = next((e.data for e in tool_ev if e.source.startswith("get_complaint") and "error" not in e.data), None)
            if comp:
                t = time.perf_counter()
                tri = (await asyncio.to_thread(self.triager.triage, comp)).to_dict()
                tool_ev.append(Evidence(f"E{len(tool_ev) + 1}", "tool", f"triage_agent({comp['complaint_id']})", json.dumps(tri), 1.0, data=tri))
                step("triage_agent", t, product=tri["product"], priority=tri["priority"], teams=tri["teams"])

        hints = entities_from_tools(tool_ev) if self.second_hop else []
        queries = list(plan.kb_queries)
        if hints:
            queries.append(" ".join(hints))
        t = time.perf_counter()
        hits = self.retriever.run(queries)
        kb_ev = RetrieverAgent.to_evidence(hits, start=len(tool_ev) + 1)
        step("retriever", t, queries=queries, hits=[e.source for e in kb_ev])

        t = time.perf_counter()
        ans = await asyncio.to_thread(self.synth.run, question, plan, kb_ev, tool_ev, hints)
        step("synthesizer", t, refused=ans.refused)

        evidence = tool_ev + kb_ev
        t = time.perf_counter()
        ans = self.verifier.run(ans, evidence)
        step("verifier", t, groundedness=ans.groundedness, removed=len(ans.removed_sentences))

        if plan.draft_escalation and not ans.refused:
            t = time.perf_counter()
            ans = await self._draft(plan, ans, tool_ev, evidence)
            step("escalation", t, draft=ans.escalation_draft)

        ans.citations = sorted({e.source for e in evidence if f"[{e.eid}]" in ans.text})
        return Result(question, ans, plan, evidence, trace)

    async def _draft(self, plan: Plan, ans: Answer, tool_ev: list[Evidence], evidence: list[Evidence]) -> Answer:
        comp = next((e.data for e in tool_ev if e.source.startswith("get_complaint") and "error" not in e.data), None)
        tri = next((e.data for e in tool_ev if e.source.startswith("triage_agent")), None)
        if not comp:
            return ans
        if not self.allow_writes:
            ans.text += "\nI can draft an escalation for this complaint once you approve it (run with --allow-writes)."
            return ans
        priority = tri["priority"] if tri else "P3"
        summary = re.sub(r"\s*\[E\d+\]", "", ans.text.split("\n")[0])[:400]
        draft = await self.tools.call(ToolCall("draft_escalation", {
            "complaint_id": comp["complaint_id"], "priority": priority, "summary": summary}))
        ev = Evidence(f"E{len(evidence) + 1}", "tool", f"draft_escalation({comp['complaint_id']})", json.dumps(draft), 1.0, data=draft)
        evidence.append(ev)
        ans.escalation_draft = draft
        ans.text += (f"\nDrafted escalation {draft.get('draft_id')} for complaint {comp['complaint_id']} at {priority}; "
                     f"status {draft.get('status')}. [{ev.eid}]")
        return ans

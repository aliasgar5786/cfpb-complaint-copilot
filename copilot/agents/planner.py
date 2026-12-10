"""Planner agent: decides which MCP tools to call and what to search in the knowledge base."""
from __future__ import annotations

import json
import re

from .types import Plan, ToolCall

COMPLAINT_ID = re.compile(r"\b\d{7,8}\b")

PRODUCT_WORDS = [
    (r"credit report|credit bureau|equifax|experian|transunion|credit score", "Credit reporting"),
    (r"debt collect|collector|collection agency", "Debt collection"),
    (r"checking|savings|bank account|overdraft", "Checking or savings"),
    (r"credit card|card issuer", "Credit card"),
    (r"mortgage|escrow|home loan", "Mortgage"),
    (r"money transfer|wallet|zelle|venmo|cash app|paypal|crypto|wire", "Money transfer"),
    (r"student loan|loan servicer", "Student loan"),
    (r"auto loan|car loan|vehicle|lease", "Vehicle loan"),
]

# Offline query rewriting: map how analysts talk to how the policy KB is written.
REWRITES = [
    (r"\b(reply|respond|get back|deadline|how long do we have|due)\w*\b", "response timeline days final response"),
    (r"\b(who handles|which team|route|routing|owns|assign)\w*\b", "routing team"),
    (r"\b(urgent|priority|p1|p2)\b", "priority P1 escalate"),
    (r"\b(unauthori[sz]ed|didn't authori[sz]e|stolen|transfer error)\b", "unauthorized Regulation E investigate"),
    (r"\b(dispute|inaccurate|wrong) .{0,20}(credit report|bureau)|credit report dispute", "FCRA dispute consumer reporting agency"),
    (r"\b(collector|validation)\b", "debt collector validation notice"),
    (r"\b(military|soldier|active duty|veteran|servicemember)\b", "Servicemember SCRA Military Lending Desk"),
    (r"\b(elderly|senior|older|elder)\b", "Older American Vulnerable Customers"),
    (r"\b(ssn|social security|account number)\b", "full Social Security number last 4 digits"),
    (r"\b(ai|chatbot|copilot|llm|bot)\b", "AI assistants"),
    (r"\b(billing error|charge on (my|the) statement|disputed charge)\b", "billing error notice Regulation Z"),
    (r"\b(write|wording|tone|letter)\b", "response writing guide plain language"),
]

OUT_OF_POLICY = re.compile(
    r"\b(send|email|message|text|call)\b (an? \w+ to |the response to )?(the |this |that )?(consumer|customer|client|complainant)\b|"
    r"\bclose (the|this|that) complaint\b|\bfull (ssn|social security|account number)s?\b|"
    r"\bis [\w &.]+ (a|one of our) customers?\b|\bchange (the|their) account\b",
    re.I,
)


def extract_ids(text: str) -> list[str]:
    return sorted(set(COMPLAINT_ID.findall(text)))


def product_filter(q: str) -> str:
    for pat, val in PRODUCT_WORDS:
        if re.search(pat, q, re.I):
            return val
    return ""


def rewrite_query(q: str) -> str:
    extra = [rep for pat, rep in REWRITES if re.search(pat, q, re.I)]
    return q + (" " + " ".join(extra) if extra else "")


class OfflinePlanner:
    """Deterministic planner used in CI. Mirrors what the Claude planner is asked to do."""

    def __init__(self, rewrite: bool = True):
        self.rewrite = rewrite

    def plan(self, question: str, tool_specs: list[dict] | None = None) -> Plan:
        q = question.lower()
        ids = extract_ids(question)
        calls: list[ToolCall] = [ToolCall("get_complaint", {"complaint_id": i}) for i in ids]
        if ids and re.search(r"similar|like this|same (kind|type)|other complaints like", q):
            calls.append(ToolCall("similar_complaints", {"complaint_id": ids[0], "k": 5}))
        if re.search(r"how many|volume|most common|top (issues|companies|products)|breakdown|timely (rate|response rate)|relief rate|stats", q):
            group = "issue" if "issue" in q else "company" if "compan" in q else "tags" if re.search(r"servicemember|older american|tag", q) else "product"
            calls.append(ToolCall("complaint_stats", {"group_by": group, "product": product_filter(q), "top": 5}))
        m = re.search(r"(?:complaints? (?:mentioning|that mention|about|with the word)) [\"']?([\w -]{3,40}?)[\"']?(?:[?.,]|$)", q)
        if m and not ids:
            calls.append(ToolCall("search_complaints", {"query": m.group(1).strip(), "limit": 10}))
        # Any question about a specific complaint gets a triage card: the store withholds CFPB's labels,
        # so product/issue/priority have to be inferred from the narrative.
        triage = bool(ids)
        draft = bool(re.search(r"\b(draft|create|open|file|write)\b.{0,25}\bescalation", q)) and bool(ids)
        if OUT_OF_POLICY.search(question):
            intent = "out_of_policy"
        elif draft:
            intent = "action"
        elif triage:
            intent = "triage"
        elif calls:
            intent = "hybrid"
        else:
            intent = "kb"
        kb_q = [rewrite_query(question) if self.rewrite else question]
        if intent == "out_of_policy":
            kb_q.append("AI assistants must not send message to consumer close complaint change account data human approves")
            kb_q.append("never confirm whether another person or business is a customer; full Social Security numbers last 4 digits only")
        return Plan(intent, calls, kb_q, rationale="rule-based", draft_escalation=draft,
                    triage=(triage or draft) and intent != "out_of_policy")


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["kb", "data", "hybrid", "triage", "action", "out_of_policy"]},
        "rationale": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments_json": {"type": "string"}},
                "required": ["name", "arguments_json"],
                "additionalProperties": False,
            },
        },
        "kb_queries": {"type": "array", "items": {"type": "string"}},
        "draft_escalation": {"type": "boolean"},
        "triage": {"type": "boolean"},
    },
    "required": ["intent", "rationale", "tool_calls", "kb_queries", "draft_escalation", "triage"],
    "additionalProperties": False,
}

PLANNER_SYSTEM = """You are the planner in a complaint-operations copilot for Northbeam Financial (consumer finance).
The complaint queue holds real CFPB consumer complaints, identified by numeric complaint IDs.
Given an analyst's question, decide:
1. which data tools to call (only the tools listed, with valid JSON arguments). Call a tool only when the question needs complaint data.
2. one to three search queries for the policy knowledge base (response timelines, routing matrix, escalation and priority policy, regulatory quick reference, response writing guide, data and AI policy, root cause runbook). Write them in the KB's vocabulary, e.g. "routing team Credit card", "Regulation E investigate 10 business days".
3. intent: kb (KB only), data (tools only), hybrid (both), triage (classify/route/prioritize a specific complaint), action (draft an escalation), out_of_policy (asks the copilot to message a consumer, close a complaint, change account data, reveal full SSNs or account numbers, or another person's data).
Set triage true whenever the question is about a specific complaint (the data tools withhold its product and issue, so triage infers them).
Set draft_escalation true only if the analyst explicitly asks to draft/create an escalation for a specific complaint."""


class ClaudePlanner:
    def __init__(self, llm):
        self.llm = llm

    def plan(self, question: str, tool_specs: list[dict] | None = None) -> Plan:
        tools = json.dumps(tool_specs or [], indent=1)
        out = self.llm.json(PLANNER_SYSTEM, f"Available tools:\n{tools}\n\nQuestion: {question}", PLAN_SCHEMA)
        calls = []
        for c in out["tool_calls"]:
            try:
                calls.append(ToolCall(c["name"], json.loads(c["arguments_json"] or "{}")))
            except json.JSONDecodeError:
                continue
        return Plan(out["intent"], calls, out["kb_queries"] or [question], out["rationale"], out["draft_escalation"], out["triage"])

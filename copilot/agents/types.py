from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class Plan:
    intent: str  # kb | data | hybrid | triage | action | out_of_policy
    tool_calls: list[ToolCall]
    kb_queries: list[str]
    rationale: str = ""
    draft_escalation: bool = False
    triage: bool = False


@dataclass
class Evidence:
    eid: str  # E1, E2, ...
    kind: str  # kb | tool
    source: str  # "KB-101 p.2" or "get_ticket(T-5101)"
    text: str
    score: float = 0.0
    data: Any = None
    doc_id: str | None = None


@dataclass
class Answer:
    text: str
    refused: bool = False
    citations: list[str] = field(default_factory=list)
    groundedness: float | None = None
    removed_sentences: list[str] = field(default_factory=list)
    escalation_draft: dict | None = None


@dataclass
class TraceStep:
    agent: str
    ms: float
    detail: dict[str, Any]

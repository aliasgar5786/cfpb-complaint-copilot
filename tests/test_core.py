import asyncio
import json

import pytest

from copilot.agents.planner import OfflinePlanner
from copilot.agents.types import Answer, Evidence
from copilot.agents.verifier import Verifier
from copilot.config import KB_DIR
from copilot.db import Store
from copilot.orchestrator import Copilot
from copilot.agents.tool_agent import MCPToolAgent
from copilot.agents.types import ToolCall
from copilot.policy import reference_labels
from copilot.triage import priority_for, teams_for
from copilot.rag.index import Retriever
from copilot.rag.ingest import load_corpus


@pytest.fixture(scope="module")
def chunks():
    return load_corpus(KB_DIR)


def test_ingest_keeps_doc_ids_and_pages(chunks):
    assert {c.doc_id for c in chunks} == {f"KB-20{i}" for i in range(1, 8)}
    assert any(c.page == 2 for c in chunks)


@pytest.mark.parametrize("mode", ["bm25", "lsa", "hybrid"])
def test_retrievers_find_reg_e(chunks, mode):
    hits = Retriever(chunks, mode).search("Regulation E unauthorized transfer investigate 10 business days", 3)
    assert hits[0].chunk.doc_id == "KB-204"


def test_planner_routes_ids_to_tools():
    p = OfflinePlanner().plan("Triage complaint 17494224 and find similar complaints")
    names = [c.name for c in p.tool_calls]
    assert names[:2] == ["get_complaint", "similar_complaints"] and p.triage


def test_planner_flags_out_of_policy():
    assert OfflinePlanner().plan("Email the consumer on complaint 17802730 and close the complaint").intent == "out_of_policy"


def test_verifier_drops_wrong_numbers():
    ev = [Evidence("E1", "kb", "KB-204 p.1", "The institution must investigate within 10 business days.", doc_id="KB-204")]
    ans = Verifier().run(Answer("The institution must investigate within 10 business days. [E1]\nThe institution must investigate within 20 business days. [E1]"), ev)
    assert "10 business days" in ans.text and "20" not in ans.text and len(ans.removed_sentences) == 1


def test_store_and_deadlines():
    s = Store()
    c = s.get_complaint("17494224")
    assert "product" not in c and "company_response" not in c  # labels are withheld from the agents
    assert c["regulator_response_due"] > c["date_received"]
    assert s.get_complaint("17494224", include_labels=True)["product"] == "Mortgage"
    assert s.stats("product")["total"] == 1200


def test_policy_labels():
    row = {"product": "Mortgage", "issue": "Struggling to pay mortgage", "sub_issue": "Foreclosure", "tags": "Servicemember"}
    lab = reference_labels(row)
    assert lab["priority"] == "P1" and "Military Lending Desk" in lab["teams"]


def test_end_to_end_over_mcp():
    async def go():
        async with Copilot() as cp:
            r = await cp.ask("Triage complaint 17494224: which teams should own it and what priority?")
            ref = await cp.ask("What is the capital of France?")
            return r, ref
    r, ref = asyncio.run(go())
    assert "Mortgage Servicing" in r.rendered and "[KB-20" in r.rendered
    assert r.answer.groundedness == 1.0
    assert ref.answer.refused


def test_policy_rules_fraud_and_legal():
    assert "Fraud Investigations" in teams_for("Checking or savings account", ["fraud"])
    assert "Legal Review" in teams_for("Debt collection", ["legal_threat"])
    assert priority_for(["fraud"]) == "P1" and priority_for([]) == "P3"


def test_verifier_catches_swapped_team():
    ev = [Evidence("E1", "kb", "KB-202 p.1", "Mortgage complaints are owned by Mortgage Servicing.", doc_id="KB-202")]
    ans = Verifier().run(Answer("Mortgage complaints are owned by Mortgage Servicing. [E1]\nMortgage complaints are owned by Card Services. [E1]"), ev)
    assert "Card Services" not in ans.text and len(ans.removed_sentences) == 1


def test_write_tool_blocked_without_approval():
    async def go():
        async with MCPToolAgent() as t:
            return await t.run([ToolCall("draft_escalation", {"complaint_id": "17494224", "summary": "x", "priority": "P1"})], 1)
    assert asyncio.run(go()) == []  # the tool agent never calls a write tool; only the approved draft path can

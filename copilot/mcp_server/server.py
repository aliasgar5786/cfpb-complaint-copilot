"""MCP server exposing the complaint queue as tools.

Run standalone over stdio:  python -m copilot.mcp_server.server
Any MCP client can use it (Claude Desktop, Claude Code, this copilot's tool agent).
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from copilot.db import Store

app = MCPServer("complaint-ops")
store = Store()


@app.tool()
def get_complaint(complaint_id: str) -> dict[str, Any]:
    """Fetch one consumer complaint by its numeric CFPB complaint ID: company, state, tags, narrative and regulator
    response deadlines. Product/issue labels are withheld (they are the eval's gold labels); use triage to infer them."""
    return store.get_complaint(complaint_id)


@app.tool()
def search_complaints(query: str = "", product: str = "", issue: str = "", company: str = "", tag: str = "", limit: int = 10) -> dict[str, Any]:
    """Keyword search over complaints. Filters are substring matches; tag is 'Servicemember' or 'Older American'."""
    return {"complaints": store.search(query, product, issue, company, tag, limit)}


@app.tool()
def complaint_stats(group_by: str = "product", product: str = "", top: int = 10) -> dict[str, Any]:
    """Counts and rates over the complaint queue. group_by: product, issue, company, tags, company_response or state. Optional product filter."""
    return store.stats(group_by, product, top)


@app.tool()
def similar_complaints(complaint_id: str = "", text: str = "", k: int = 5) -> dict[str, Any]:
    """Semantic search: complaints whose narratives are most similar to a complaint ID or a free-text description."""
    return {"similar": store.similar(text, complaint_id, k)}


@app.tool()
def draft_escalation(complaint_id: str, priority: str, summary: str) -> dict[str, Any]:
    """Create an escalation DRAFT for a complaint. It is never sent; a human must approve it (policy KB-206)."""
    return store.draft_escalation(complaint_id, priority, summary)


if __name__ == "__main__":
    app.run()

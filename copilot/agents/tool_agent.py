"""Tool agent: executes planned tool calls against the MCP server over stdio."""
from __future__ import annotations

import json
import sys

from mcp import Client, StdioServerParameters

from ..config import ROOT
from .types import Evidence, ToolCall

READ_ONLY = {"get_complaint", "search_complaints", "complaint_stats", "similar_complaints"}
WRITE_TOOLS = {"draft_escalation"}


class MCPToolAgent:
    def __init__(self):
        self.params = StdioServerParameters(command=sys.executable, args=["-m", "copilot.mcp_server.server"], cwd=str(ROOT))
        self.client: Client | None = None
        self.specs: list[dict] = []

    async def __aenter__(self):
        self.client = Client(self.params)
        await self.client.__aenter__()
        listed = await self.client.list_tools()
        self.specs = [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in listed.tools]
        return self

    async def __aexit__(self, *exc):
        if self.client:
            await self.client.__aexit__(*exc)

    async def call(self, call: ToolCall) -> dict:
        res = await self.client.call_tool(call.name, call.args)
        if res.structured_content is not None:
            data = res.structured_content
        else:
            text = "".join(getattr(c, "text", "") for c in res.content)
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = {"text": text}
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        return data

    async def run(self, calls: list[ToolCall], start: int) -> list[Evidence]:
        out, known = [], {s["name"] for s in self.specs}
        for call in calls:
            if call.name not in known or call.name in WRITE_TOOLS:
                continue  # writes only happen through the explicit approval path
            data = await self.call(call)
            arg = ", ".join(str(v) for v in call.args.values())
            out.append(Evidence(f"E{start + len(out)}", "tool", f"{call.name}({arg})", json.dumps(data), 1.0, data=data))
        return out

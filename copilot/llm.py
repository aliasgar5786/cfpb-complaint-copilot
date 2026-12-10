"""Thin wrapper over the Anthropic SDK used by the Claude backend.

Credentials: `ant auth login` (or ANTHROPIC_API_KEY). The SDK picks either up.
"""
from __future__ import annotations

import json
from typing import Any

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLLM:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic  # imported lazily so the offline backend has no dependency on it

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def _create(self, system: str, user: str, max_tokens: int, output_format: dict | None = None):
        output_config: dict[str, Any] = {"effort": self.effort}
        if output_format:
            output_config["format"] = output_format
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
            betas=[FALLBACK_BETA],
            fallbacks="default",  # server-side fallback if a safety classifier declines
        )
        self.usage["calls"] += 1
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            raise RuntimeError("model declined the request")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"output truncated at max_tokens={max_tokens}")
        return "".join(b.text for b in resp.content if b.type == "text")

    def text(self, system: str, user: str, max_tokens: int = 4000) -> str:
        return self._create(system, user, max_tokens)

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 4000) -> dict:
        raw = self._create(system, user, max_tokens, {"type": "json_schema", "schema": schema})
        return json.loads(raw)

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "data" / "kb"
COMPLAINTS_PATH = ROOT / "data" / "complaints.jsonl"


@dataclass
class Settings:
    """Runtime settings. `backend` picks who does the reasoning.

    - "offline": deterministic rule-based planner + extractive synthesizer. No API key,
      fully reproducible, used in CI so the eval is a real regression gate.
    - "claude": Claude plans, writes the answer and judges it (needs ANTHROPIC_API_KEY
      or `ant auth login`).
    """

    backend: str = field(default_factory=lambda: os.getenv("COPILOT_BACKEND", "offline"))
    model: str = field(default_factory=lambda: os.getenv("COPILOT_MODEL", "claude-opus-5-5"))
    # A different model from the one under test, to limit self-preference in LLM-as-judge.
    judge_model: str = field(default_factory=lambda: os.getenv("COPILOT_JUDGE_MODEL", "claude-sonnet-5-5"))
    retriever: str = "hybrid"  # bm25 | lsa | hybrid
    top_k: int = 5
    use_verifier: bool = True
    min_retrieval_score: float = 0.02  # below this (and no tool data) the copilot declines

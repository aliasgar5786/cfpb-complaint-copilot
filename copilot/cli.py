"""Command line entry point.

    python -m copilot.cli "Why is T-5110 stuck and should we re-transmit?"
    python -m copilot.cli --trace --backend claude "..."
"""
from __future__ import annotations

import argparse
import asyncio
import json

from .config import Settings
from .orchestrator import Copilot


async def _main(args) -> None:
    s = Settings()
    if args.backend:
        s.backend = args.backend
    s.retriever = args.retriever
    async with Copilot(s, allow_writes=args.allow_writes) as cp:
        r = await cp.ask(args.question)
    print(r.rendered)
    if r.answer.removed_sentences:
        print(f"\n(verifier removed {len(r.answer.removed_sentences)} unsupported sentence(s))")
    if args.trace:
        print("\n--- trace ---")
        for st in r.trace:
            print(f"{st.agent:<12} {st.ms:>8.1f} ms  {json.dumps(st.detail, default=str)[:220]}")


def main() -> None:
    p = argparse.ArgumentParser(description="Support-ops escalation copilot")
    p.add_argument("question")
    p.add_argument("--backend", choices=["offline", "claude"])
    p.add_argument("--retriever", default="hybrid", choices=["bm25", "lsa", "hybrid"])
    p.add_argument("--trace", action="store_true")
    p.add_argument("--allow-writes", action="store_true", help="let the copilot create escalation DRAFTS (never sends)")
    asyncio.run(_main(p.parse_args()))


if __name__ == "__main__":
    main()

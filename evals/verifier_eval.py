"""Fault-injection test for the verifier agent.

The offline synthesizer is extractive, so it cannot hallucinate and the "verifier off" ablation shows no
difference. To measure the verifier itself, take every cited sentence the copilot produced on the dev set
and create corrupted copies of it: a changed number, a swapped ID or team name, or a claim cited to the
wrong evidence. A good verifier keeps the originals and removes the corrupted copies.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import random
import re

from copilot.agents.types import Answer
from copilot.agents.verifier import TAG, Verifier, split_sentences
from copilot.config import Settings
from copilot.orchestrator import Copilot

import os

HERE = pathlib.Path(__file__).parent
DEBUG = bool(os.getenv("DEBUG"))
TEAMS = ["Card Services", "Deposit Operations", "Mortgage Servicing", "Auto Finance", "Student Lending",
         "Collections Compliance", "Credit Bureau Disputes", "Payments and Digital Wallet"]


def corrupt(sent: str, rng: random.Random, other_eids: list[str]):
    body = TAG.sub("", sent)
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", body)
    if nums:
        n = rng.choice(nums)
        new = str(int(float(n)) + rng.choice([1, 3, 7, 30])) if "." not in n else n + "1"
        yield "number_changed", sent.replace(n, new, 1)
    for t in TEAMS:
        if t in body:
            yield "team_swapped", sent.replace(t, rng.choice([x for x in TEAMS if x != t]))
            break
    tags = TAG.findall(sent)
    wrong = [e for e in other_eids if e not in tags]
    if tags and wrong:
        yield "wrong_citation", TAG.sub(f"[{rng.choice(wrong)}]", sent)
    yield "uncited_claim", body.strip() + " This always applies to every complaint regardless of product."


async def main() -> None:
    rng = random.Random(0)
    items = [json.loads(l) for l in (HERE / "golden_qa.jsonl").read_text().splitlines()]
    v = Verifier()
    kept_clean = total_clean = 0
    caught: dict[str, list[int]] = {}
    # Verifier disabled inside the pipeline so the 'clean' sentences are the synthesizer's raw output.
    async with Copilot(Settings(use_verifier=False), allow_writes=False) as cp:
        for it in items:
            r = await cp.ask(it["question"])
            eids = [e.eid for e in r.evidence]
            for line in r.answer.text.split("\n"):
                sents = [x for x in split_sentences(line) if TAG.search(x)]
                if not sents:
                    continue
                # Clean: verify the whole line as the pipeline would, so line-level tag inheritance applies.
                removed = Verifier().run(Answer(line), r.evidence).removed_sentences
                total_clean += len(sents)
                kept_clean += sum(1 for x in sents if not any(TAG.sub("", x).strip() in d for d in removed))
                for sent in sents:
                    for kind, bad in corrupt(sent, rng, eids):
                        res = v.run(Answer(line.replace(sent, bad, 1)), r.evidence).removed_sentences
                        hit = bool(set(res) - set(removed))  # something beyond the clean-line removals was dropped
                        caught.setdefault(kind, []).append(int(hit))
                        if not hit and DEBUG:
                            print(kind, "|", bad[:160])
    out = {"clean_sentences": total_clean, "clean_kept_rate": round(kept_clean / total_clean, 3),
           "catch_rate_by_fault": {k: {"n": len(x), "caught": round(sum(x) / len(x), 3)} for k, x in caught.items()},
           "catch_rate_overall": round(sum(map(sum, caught.values())) / sum(map(len, caught.values())), 3),
           # uncited_claim is the easy case (no tag at all); this rate leaves it out.
           "catch_rate_nontrivial": round(sum(sum(x) for k, x in caught.items() if k != "uncited_claim")
                                          / sum(len(x) for k, x in caught.items() if k != "uncited_claim"), 3)}
    (HERE / "results" / "verifier_fault_injection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(main())

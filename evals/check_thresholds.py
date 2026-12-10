"""CI regression gate: fail the build if the offline eval drops below these floors."""
from __future__ import annotations

import json
import pathlib
import sys

R = pathlib.Path(__file__).parent / "results"
FLOORS = {
    ("qa_offline.json", "retrieval_recall@5"): 0.95,
    ("qa_offline.json", "fact_recall_answerable"): 0.85,
    ("qa_offline.json", "refusal_recall"): 0.95,
    ("qa_offline.json", "over_refusal_rate"): None,
    ("qa_offline_blind_qa.json", "fact_recall_answerable"): 0.80,
    ("qa_offline_blind_qa.json", "refusal_accuracy"): 0.85,
    ("qa_offline.json", "triage_teams_acc"): 0.6,
    ("triage_offline.json", "product_accuracy"): 0.78,
    ("verifier_fault_injection.json", "catch_rate_overall"): 0.95,
    ("verifier_fault_injection.json", "clean_kept_rate"): 0.98,
}


def main() -> int:
    bad = 0
    for (f, k), floor in FLOORS.items():
        data = json.loads((R / f).read_text())
        s = data["summary"] if "summary" in data else (data if k in data else next(iter(data.values()))["summary"])
        if floor is None:  # ceiling checks: lower is better
            ok = s[k] is not None and s[k] <= 0.05
            floor = "<= 0.05"
        else:
            ok = s[k] is not None and s[k] >= floor
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {f:<28} {k:<24} {s[k]} (floor {floor})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

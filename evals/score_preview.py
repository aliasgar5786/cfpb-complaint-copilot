"""Score triage predictions stored as JSONL (complaint_id + triage fields) with the same metrics as run_eval.

Used for the LLM preview run in evals/llm_preview/, produced by Claude Opus 5.5 reading each held-out complaint
with the exact ClaudeTriage system prompt and schema (run through Claude Code subagents because the build
environment had no API key). Re-run the real API path with `python -m evals.run_eval triage --backend claude`.
"""
from __future__ import annotations

import json
import pathlib
import sys

from copilot.policy import reference_labels
from copilot.triage import load_rows, priority_for, teams_for

from . import metrics as M
from .run_eval import RESULTS, confusion_chart


def main(path: str) -> None:
    preds = {p["complaint_id"]: p for p in map(json.loads, pathlib.Path(path).read_text().splitlines())}
    rows = []
    for r in load_rows("test"):
        p, g = preds[r["complaint_id"]], reference_labels(r)
        rows.append({"complaint_id": r["complaint_id"], "gold_product": r["product"], "pred_product": p["product"],
                     "gold_issue": r["issue"], "pred_issue": p["issue"], "gold_priority": g["priority"], "pred_priority": priority_for(p["reasons"]),
                     "gold_escalate": g["escalate"], "pred_escalate": bool(p["reasons"]), "gold_teams": g["teams"],
                     "pred_teams": teams_for(p["product"], p["reasons"])})
    n = len(rows)
    tp = sum(x["pred_escalate"] and x["gold_escalate"] for x in rows)
    fp = sum(x["pred_escalate"] and not x["gold_escalate"] for x in rows)
    fn = sum(not x["pred_escalate"] and x["gold_escalate"] for x in rows)
    ep, er, ef = M.prf1(tp, fp, fn)
    s = {"system": "claude_opus_5_5_preview", "n": n,
         "product_accuracy": round(sum(x["pred_product"] == x["gold_product"] for x in rows) / n, 3),
         "product_macro_f1": round(M.macro_f1([x["pred_product"] for x in rows], [x["gold_product"] for x in rows]), 3),
         "issue_accuracy": round(sum(x["pred_issue"] == x["gold_issue"] for x in rows) / n, 3),
         "routing_exact_match": round(sum(set(x["pred_teams"]) == set(x["gold_teams"]) for x in rows) / n, 3),
         "priority_accuracy": round(sum(x["pred_priority"] == x["gold_priority"] for x in rows) / n, 3),
         "escalation_precision": round(ep, 3), "escalation_recall": round(er, 3), "escalation_f1": round(ef, 3)}
    (RESULTS / "triage_claude_preview.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1))
    confusion_chart(rows, RESULTS / "triage_confusion_claude_preview.png", f"Product routing, Claude Opus 5.5 zero-shot (n={n})")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "evals/llm_preview/claude_subagent_triage.jsonl")

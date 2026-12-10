"""Build ONE shared adjudication set for both triage systems.

Cases: every complaint where either system disagrees with the CFPB-derived label (product or escalation),
plus a random sample of complaints where both systems agree with the label (to estimate label noise in the
cases nobody questions). The adjudicator sees the narrative, tags and the candidate answers in shuffled order,
never which system (or the label) produced which option. One verdict per case scores both systems.
"""
from __future__ import annotations

import json
import pathlib
import random

from copilot.triage import load_rows

HERE = pathlib.Path(__file__).parent
R, P = HERE / "results", HERE / "llm_preview"


def main(sample_agree: int = 25, seed: int = 5) -> None:
    rng = random.Random(seed)
    base = {r["complaint_id"]: r for r in json.loads((R / "triage_offline.json").read_text())["rows"]}
    llm = {r["complaint_id"]: r for r in json.loads((R / "triage_claude_preview.json").read_text())["rows"]}
    src = {r["complaint_id"]: r for r in load_rows("test")}
    cases, key = [], {}
    agree_p = [c for c in base if base[c]["pred_product"] == llm[c]["pred_product"] == base[c]["gold_product"]]
    agree_e = [c for c in base if base[c]["pred_escalate"] == llm[c]["pred_escalate"] == base[c]["gold_escalate"]]
    sp, se = set(rng.sample(agree_p, sample_agree)), set(rng.sample(agree_e, sample_agree))
    for cid in sorted(base):
        b, l, row = base[cid], llm[cid], src[cid]
        common = {"complaint_id": cid, "tags": row.get("tags") or "none", "narrative": row["narrative"]}
        if b["pred_product"] != b["gold_product"] or l["pred_product"] != l["gold_product"] or cid in sp:
            opts = sorted({b["gold_product"], b["pred_product"], l["pred_product"]})
            rng.shuffle(opts)
            letters = "ABC"[: len(opts)]
            cases.append({"case": f"P-{cid}", "type": "product", **common, "options": dict(zip(letters, opts))})
            key[f"P-{cid}"] = {"label": b["gold_product"], "baseline": b["pred_product"], "claude": l["pred_product"],
                               "sampled_agreement": cid in sp}
        if b["pred_escalate"] != b["gold_escalate"] or l["pred_escalate"] != l["gold_escalate"] or cid in se:
            cases.append({"case": f"E-{cid}", "type": "escalation", **common})
            key[f"E-{cid}"] = {"label": b["gold_escalate"], "baseline": b["pred_escalate"], "claude": l["pred_escalate"],
                               "sampled_agreement": cid in se}
    rng.shuffle(cases)
    (P / "unified_cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases) + "\n")
    (P / "unified_key.json").write_text(json.dumps(key, indent=1))
    print(len(cases), "cases:", sum(c["type"] == "product" for c in cases), "product,",
          sum(c["type"] == "escalation" for c in cases), "escalation")


if __name__ == "__main__":
    main()

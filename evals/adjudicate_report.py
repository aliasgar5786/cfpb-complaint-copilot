"""Re-score both triage systems against ONE shared adjudicated gold set.

See build_adjudication.py for how cases are chosen. Each system is scored on all 200 test complaints:
where a case was adjudicated, the adjudicator's verdict replaces the CFPB-derived label; elsewhere the label
stands. Product is scored two ways: strict (prediction must equal the adjudicator's best choice) and lenient
(any option the adjudicator marked defensible). "Unclear" escalation verdicts are dropped for both systems.
The sampled agreement cases estimate how often the label is wrong when nobody disputes it.
Caveat: the adjudicator is an LLM (Claude Sonnet 5.5, a different model from the one under test). A 50-case
human spot-check is the planned next step.
"""
from __future__ import annotations

import json
import pathlib

from . import metrics as M

HERE = pathlib.Path(__file__).parent
P, R = HERE / "llm_preview", HERE / "results"


def score(rows, cases, verdicts):
    prod_strict = prod_lenient = 0
    esc, per_row = [], []
    for r in rows:
        cid = r["complaint_id"]
        pv = verdicts.get(f"P-{cid}")
        if pv is None:
            ok = r["pred_product"] == r["gold_product"]
            prod_strict += ok
            prod_lenient += ok
            per_row.append(int(ok))
        else:
            opts = cases[f"P-{cid}"]["options"]
            prod_strict += r["pred_product"] == opts[pv["best"]]
            per_row.append(int(r["pred_product"] == opts[pv["best"]]))
            prod_lenient += r["pred_product"] in {opts[x] for x in pv["acceptable"] if x in opts}
        ev = verdicts.get(f"E-{cid}")
        if ev is not None and ev["escalate"] == "unclear":
            continue
        gold = ev["escalate"] if ev is not None else r["gold_escalate"]
        esc.append((r["pred_escalate"], gold))
    tp = sum(p and g for p, g in esc); fp = sum(p and not g for p, g in esc); fn = sum(not p and g for p, g in esc)
    p, rc, f1 = M.prf1(tp, fp, fn)
    n = len(rows)
    return per_row, {"product_acc_strict": round(prod_strict / n, 3), "product_acc_strict_ci95": M.bootstrap_ci(per_row), "product_acc_lenient": round(prod_lenient / n, 3),
            "escalation_precision": round(p, 3), "escalation_recall": round(rc, 3), "escalation_f1": round(f1, 3),
            "escalation_cases_scored": len(esc)}


def main():
    cases = {c["case"]: c for c in map(json.loads, (P / "unified_cases.jsonl").read_text().splitlines())}
    verdicts = {v["case"]: v for v in map(json.loads, (P / "unified_verdicts.jsonl").read_text().splitlines())}
    key = json.loads((P / "unified_key.json").read_text())
    assert set(cases) == set(verdicts), "every case needs exactly one verdict"
    # How often did the adjudicator side with the original label, per case type and origin?
    audit = {}
    for cid, k in key.items():
        v = verdicts[cid]
        if cid.startswith("P-"):
            agrees = cases[cid]["options"][v["best"]] == k["label"]
        else:
            agrees = v["escalate"] == k["label"] if v["escalate"] != "unclear" else None
        grp = ("product" if cid.startswith("P-") else "escalation") + ("_sampled_agreements" if k["sampled_agreement"] else "_disputed")
        a = audit.setdefault(grp, {"n": 0, "label_upheld": 0, "unclear": 0})
        a["n"] += 1
        a["label_upheld"] += agrees is True
        a["unclear"] += agrees is None
    out = {"label_audit": audit}
    strict = {}
    for name, path in [("baseline_tfidf_lr", R / "triage_offline.json"), ("claude_opus_5_5_preview", R / "triage_claude_preview.json")]:
        rows = json.loads(path.read_text())["rows"]
        raw = json.loads(path.read_text())["summary"]
        per_row, sc = score(rows, cases, verdicts)
        strict[name] = per_row
        out[name] = {"raw_label_product_acc": raw["product_accuracy"], "raw_label_escalation_f1": raw["escalation_f1"], **sc}
    # Paired bootstrap of the strict product-accuracy gap (same 200 complaints for both systems).
    diff = [c - b for c, b in zip(strict["claude_opus_5_5_preview"], strict["baseline_tfidf_lr"])]
    out["claude_minus_baseline_product_strict"] = {"mean": round(sum(diff) / len(diff), 3), "ci95": M.bootstrap_ci(diff)}
    (R / "triage_adjudicated.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

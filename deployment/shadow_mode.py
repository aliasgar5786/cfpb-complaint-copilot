"""Shadow-mode replay: what a 4-to-8 week pilot of the copilot would have shown a complaint team.

Replays the 200 held-out complaints in the order CFPB received them, one cohort per ISO week, as if the copilot
had run on each new complaint without acting on it. For each week it reports what the pilot charter
(deployment/02_pilot_charter.md) asks the team to review, and at the end it applies the charter's go/no-go gates.

"Analyst decision" = the adjudicated gold label (evals/adjudicate_report.py): the shared blind verdict where a
case was disputed, otherwise CFPB's own label. That stands in for what analysts actually did; in a real pilot it is
the team's own routing, pulled from their case system.

Three operating policies are compared, all from predictions already in evals/results:
  A. baseline only        TF-IDF + logistic regression + escalation rules (no LLM cost)
  B. Claude only          zero-shot Claude (preview run, see README)
  C. agreement routing    auto-route product only when A and B agree; send disagreements to a person.
                          Escalate if EITHER system says escalate (rules are a free safety net).
Run:  python -m deployment.shadow_mode
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV, OUT = ROOT / "evals", ROOT / "deployment" / "results"


def load_gold():
    cases = {c["case"]: c for c in map(json.loads, (EV / "llm_preview/unified_cases.jsonl").read_text().splitlines())}
    verdicts = {v["case"]: v for v in map(json.loads, (EV / "llm_preview/unified_verdicts.jsonl").read_text().splitlines())}
    return cases, verdicts


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson interval for a proportion: honest at small n and near 100%."""
    if n == 0:
        return None
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 3), round(c + h, 3)]


def gold_for(row, cases, verdicts):
    cid = row["complaint_id"]
    pv = verdicts.get(f"P-{cid}")
    product = cases[f"P-{cid}"]["options"][pv["best"]] if pv else row["gold_product"]
    ev = verdicts.get(f"E-{cid}")
    esc = row["gold_escalate"] if ev is None else (None if ev["escalate"] == "unclear" else ev["escalate"])
    return product, esc


def main():
    charter = yaml.safe_load((ROOT / "deployment/gates.yaml").read_text())
    cases, verdicts = load_gold()
    base = {r["complaint_id"]: r for r in json.loads((EV / "results/triage_offline.json").read_text())["rows"]}
    llm = {r["complaint_id"]: r for r in json.loads((EV / "results/triage_claude_preview.json").read_text())["rows"]}
    meta = {c["complaint_id"]: c for c in map(json.loads, (ROOT / "data/complaints.jsonl").read_text().splitlines())}

    weeks = collections.defaultdict(list)
    for cid in base:
        d = dt.date.fromisoformat(meta[cid]["date_received"])
        weeks[d - dt.timedelta(days=d.weekday())].append(cid)

    def blank():
        return collections.Counter()

    per_week, total = [], {p: blank() for p in "ABC"}
    for wk in sorted(weeks):
        wk_c = {p: blank() for p in "ABC"}
        for cid in weeks[wk]:
            gp, ge = gold_for(base[cid], cases, verdicts)
            a, b = base[cid], llm[cid]
            preds = {
                "A": (a["pred_product"], a["pred_escalate"], True),
                "B": (b["pred_product"], b["pred_escalate"], True),
                # C: product auto-routed only on agreement; otherwise a person decides (counted as correct work, not error)
                "C": (b["pred_product"] if a["pred_product"] == b["pred_product"] else None,
                      a["pred_escalate"] or b["pred_escalate"], a["pred_product"] == b["pred_product"]),
            }
            for p, (prod, esc, auto) in preds.items():
                c = wk_c[p]
                c["n"] += 1
                c["auto"] += auto
                if auto:
                    c["auto_correct"] += prod == gp
                    c["misroutes"] += prod != gp
                else:
                    c["to_human"] += 1
                if ge is not None:
                    c["esc_pos"] += ge
                    c["esc_tp"] += bool(esc and ge)
                    c["esc_missed"] += bool(ge and not esc)
                    c["esc_false_alarm"] += bool(esc and not ge)
        for p in "ABC":
            total[p].update(wk_c[p])
        per_week.append((wk, wk_c))

    def rates(c):
        return {
            "complaints": c["n"],
            "auto_routed_share": round(c["auto"] / c["n"], 3),
            "auto_route_accuracy": round(c["auto_correct"] / c["auto"], 3) if c["auto"] else None,
            "auto_route_accuracy_ci95": wilson(c["auto_correct"], c["auto"]),
            "misroutes": c["misroutes"],
            "sent_to_human": c["to_human"],
            "escalation_recall": round(c["esc_tp"] / c["esc_pos"], 3) if c["esc_pos"] else None,
            "escalation_recall_ci95": wilson(c["esc_tp"], c["esc_pos"]),
            "missed_escalations": c["esc_missed"],
            "false_alarms": c["esc_false_alarm"],
        }

    names = {"A": "Baseline only (rules + TF-IDF)", "B": "Claude only", "C": "Agreement routing (recommended)"}
    summary = {p: rates(total[p]) for p in "ABC"}
    gates = charter["gates"]

    def check(r):
        out = []
        for g in gates:
            v = r.get(g["metric"])
            ok = v is not None and (v >= g["min"] if "min" in g else v <= g["max"])
            out.append({"gate": g["name"], "metric": g["metric"], "value": v,
                        "threshold": (">= " + str(g["min"])) if "min" in g else ("<= " + str(g["max"])), "pass": ok})
        return out

    verdict = {p: check(summary[p]) for p in "ABC"}
    result = {"weeks": [{"week_of": str(w), **{p: rates(c[p]) for p in "ABC"}} for w, c in per_week],
              "summary": summary, "gates": verdict,
              "go": {p: all(g["pass"] for g in verdict[p]) for p in "ABC"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shadow_mode.json").write_text(json.dumps(result, indent=1))

    L = ["# Shadow-mode replay: results", "",
         f"Replay of {sum(len(v) for v in weeks.values())} held-out complaints over {len(weeks)} weekly cohorts "
         f"({min(weeks)} to {max(weeks)}). Generated by `python -m deployment.shadow_mode`; do not edit by hand.", "",
         "## Policies over the whole replay", "",
         "| Policy | Auto-routed | Auto-route accuracy | Misroutes | To a person | Escalation recall | Missed escalations | False alarms | Charter verdict |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p in "ABC":
        s = summary[p]
        L.append(f"| {names[p]} | {s['auto_routed_share']:.0%} | {s['auto_route_accuracy']:.1%} ({s['auto_route_accuracy_ci95'][0]:.0%}-{s['auto_route_accuracy_ci95'][1]:.0%}) | {s['misroutes']} | {s['sent_to_human']} | "
                 f"{s['escalation_recall']:.1%} ({s['escalation_recall_ci95'][0]:.0%}-{s['escalation_recall_ci95'][1]:.0%}) | {s['missed_escalations']} | {s['false_alarms']} | {'GO' if result['go'][p] else 'NO-GO'} |")
    L += ["", "Brackets are 95% Wilson intervals. Escalation recall is over the "
          f"{total['C']['esc_pos']} complaints whose adjudicated label says escalate.", "",
          "**Read with care.** The gates were written after the offline and preview evals, on the same 200 complaints, "
          "so this replay shows the pilot's reporting and decision logic, not an independent test of policy C. "
          "A real pilot re-checks the gates on new weeks of complaints the copilot has never seen.", "", "## Charter gates", ""]
    for p in "ABC":
        L.append(f"**{names[p]}**: " + "; ".join(f"{g['gate']} {g['value']} ({g['threshold']}) {'pass' if g['pass'] else 'FAIL'}" for g in verdict[p]))
        L.append("")
    L += ["## Week by week, recommended policy", "",
          "| Week of | Complaints | Auto-routed | Misroutes | To a person | Escalations missed | False alarms |", "|---|---|---|---|---|---|---|"]
    for w, c in per_week:
        r = rates(c["C"])
        L.append(f"| {w} | {r['complaints']} | {r['auto_routed_share']:.0%} | {r['misroutes']} | {r['sent_to_human']} | {r['missed_escalations']} | {r['false_alarms']} |")
    L += ["", "Weekly cohorts are small (the sample is 25 complaints per product, not a real inflow), so read the weekly rows "
          "as the shape of the report a team would review, not as a trend."]
    (OUT / "SHADOW_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

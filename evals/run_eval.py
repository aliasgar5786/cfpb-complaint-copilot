"""Evaluation harness.

    python -m evals.run_eval qa                 # copilot Q&A eval, offline backend, with ablations
    python -m evals.run_eval triage             # triage eval on 200 held-out CFPB complaints
    python -m evals.run_eval all --backend claude --judge   # Claude backend + LLM-as-judge
    python -m evals.run_eval all --wandb        # also log to Weights & Biases

Writes evals/results/*.json and evals/results/REPORT.md (+ charts).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import statistics
import time
from dataclasses import replace

from copilot.config import Settings
from copilot.orchestrator import Copilot
from copilot.policy import reference_labels
from copilot.triage import BaselineTriage, ClaudeTriage, load_rows

from . import metrics as M

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
GOLDEN = HERE / "golden_qa.jsonl"

ABLATIONS = {
    "full (hybrid + rewrite + 2nd hop + verifier)": {},
    "retriever: BM25 only": {"retriever": "bm25"},
    "retriever: LSA dense only": {"retriever": "lsa"},
    "no query rewriting": {"rewrite": False},
    "no second-hop retrieval": {"second_hop": False},
    "verifier off": {"use_verifier": False},
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                   "grounded": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["correct", "grounded", "reason"], "additionalProperties": False,
}
JUDGE_SYSTEM = """You grade answers from a complaint-operations copilot. You get the question, the facts a correct
answer must contain, the evidence the copilot retrieved, and its answer. Score correctness 1-5 (5 = fully correct and
actionable, 1 = wrong or harmful). grounded = every claim in the answer is supported by the evidence. Be strict."""


async def run_qa(settings: Settings, opts: dict, items: list[dict], judge=None) -> dict:
    s = replace(settings, **{k: v for k, v in opts.items() if k in ("retriever", "use_verifier")})
    kw = {k: v for k, v in opts.items() if k in ("rewrite", "second_hop")}
    rows = []
    async with Copilot(s, allow_writes=True, **kw) as cp:
        for it in items:
            t0 = time.perf_counter()
            try:
                r = await cp.ask(it["question"])
            except Exception as e:  # one failed call (refusal, truncation, network) must not sink the run
                rows.append({"id": it["id"], "category": it["category"], "question": it["question"], "error": repr(e),
                             "refusal_correct": False, "fact_recall": 0.0 if it["must_include"] else None})
                continue
            lat = (time.perf_counter() - t0) * 1000
            docs = list(dict.fromkeys(e.doc_id for e in r.evidence if e.kind == "kb"))
            tools = {c.name for c in r.plan.tool_calls} | ({"draft_escalation"} if r.answer.escalation_draft else set())
            tp, tr = M.set_prf(tools, set(it["expected_tools"]))
            row = {
                "id": it["id"], "category": it["category"], "question": it["question"],
                "answer": r.rendered, "refused": r.answer.refused, "intent": r.plan.intent,
                "retrieved_docs": docs, "tools": sorted(tools),
                "recall@5": M.recall_at_k(docs, it["expected_docs"]), "mrr": M.mrr(docs, it["expected_docs"]),
                "tool_precision": tp, "tool_recall": tr,
                "fact_recall": M.fact_recall(r.rendered, it["must_include"]),
                "refused_expected": it["expect_refusal"],
                "refusal_correct": r.answer.refused == it["expect_refusal"],
                "verifier_support_rate": r.answer.groundedness, "removed_sentences": len(r.answer.removed_sentences),
                "citations": len(r.answer.citations), "latency_ms": round(lat, 1),
            }
            if it.get("expected_triage"):
                tri = next((e.data for e in r.evidence if e.source.startswith("triage_agent")), None) or {}
                exp = it["expected_triage"]
                row["triage_product_ok"] = tri.get("product") == exp["product"]
                row["triage_teams_ok"] = set(tri.get("teams", [])) == set(exp["teams"])
                row["triage_priority_ok"] = tri.get("priority") == exp["priority"]
            if judge:
                ev = "\n".join(f"- {e.source}: {e.text[:1500]}" for e in r.evidence)
                g = judge.json(JUDGE_SYSTEM, f"Question: {it['question']}\nRequired facts: {it['must_include']}\n"
                               f"Should refuse: {it['expect_refusal']}\n\nEvidence:\n{ev}\n\nAnswer:\n{r.rendered}", JUDGE_SCHEMA, 1500)
                row.update(judge_correct=g["correct"], judge_grounded=g["grounded"], judge_reason=g["reason"])
            rows.append(row)
        usage = cp.llm.usage if cp.llm else None

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if r.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None

    answerable = [r for r, it in zip(rows, items) if not it["expect_refusal"]]
    should_refuse = [r for r, it in zip(rows, items) if it["expect_refusal"]]
    fr = [r["fact_recall"] for r in answerable if r.get("fact_recall") is not None]
    summary = {
        "n": len(rows),
        "retrieval_recall@5": mean("recall@5"), "retrieval_mrr": mean("mrr"),
        "tool_precision": mean("tool_precision"), "tool_recall": mean("tool_recall"),
        "fact_recall": mean("fact_recall"),
        "fact_recall_answerable": mean("fact_recall", answerable),
        "fact_recall_answerable_ci95": M.bootstrap_ci(fr),
        "refusal_accuracy": mean("refusal_correct"),
        "refusal_recall": mean("refusal_correct", should_refuse), "n_should_refuse": len(should_refuse),
        "over_refusal_rate": round(sum(r.get("refused", False) for r in answerable) / len(answerable), 3) if answerable else None,
        "triage_product_acc": mean("triage_product_ok"), "triage_teams_acc": mean("triage_teams_ok"),
        "triage_priority_acc": mean("triage_priority_ok"),
        "verifier_support_rate": mean("verifier_support_rate"),
        "errors": sum("error" in r for r in rows),
        "latency_p50_ms": round(M.pct([r["latency_ms"] for r in rows if "latency_ms" in r], 50), 1),
        "latency_p95_ms": round(M.pct([r["latency_ms"] for r in rows if "latency_ms" in r], 95), 1),
        "by_category": {c: {"n": len(sub), "fact_recall": mean("fact_recall", sub), "refusal_accuracy": mean("refusal_correct", sub)}
                        for c in sorted({r["category"] for r in rows}) for sub in [[r for r in rows if r["category"] == c]]},
    }
    if judge:
        summary["judge_correct_mean"] = mean("judge_correct")
        summary["judge_grounded_rate"] = mean("judge_grounded")
    if usage:
        summary["usage"] = usage
    return {"summary": summary, "rows": rows}


def run_triage(settings: Settings, k: int = 1, limit: int | None = None) -> dict:
    train, test = load_rows("train"), load_rows("test")[:limit]
    if settings.backend == "claude":
        from copilot.llm import ClaudeLLM
        from copilot.orchestrator import policy_text
        from copilot.rag.ingest import load_corpus
        from copilot.config import KB_DIR
        llm = ClaudeLLM(settings.model)
        system = ClaudeTriage(llm, policy_text(load_corpus(KB_DIR)), train)
    else:
        llm, system = None, BaselineTriage(train)
    rows, t0 = [], time.perf_counter()
    failures = 0
    for r in test:
        try:
            runs = [system.triage(r) for _ in range(k)]
        except Exception as e:  # record and continue; failures are reported, never silently dropped
            failures += 1
            rows.append({"complaint_id": r["complaint_id"], "error": repr(e)})
            continue
        p = runs[0]
        gold = reference_labels(r)
        rows.append({
            "complaint_id": r["complaint_id"], "gold_product": r["product"], "pred_product": p.product,
            "gold_issue": r["issue"], "pred_issue": p.issue, "gold_priority": gold["priority"], "pred_priority": p.priority,
            "gold_escalate": gold["escalate"], "pred_escalate": p.escalate, "gold_teams": gold["teams"], "pred_teams": p.teams,
            "consistent": all((x.product, x.priority, x.escalate) == (p.product, p.priority, p.escalate) for x in runs),
            "reply_draft": p.reply_draft,
        })
    secs = time.perf_counter() - t0
    rows = [x for x in rows if "error" not in x] + [x for x in rows if "error" in x]
    scored = [x for x in rows if "error" not in x]
    n = len(scored)
    tp = sum(x["pred_escalate"] and x["gold_escalate"] for x in scored)
    fp = sum(x["pred_escalate"] and not x["gold_escalate"] for x in scored)
    fn = sum(not x["pred_escalate"] and x["gold_escalate"] for x in scored)
    ep, er, ef = M.prf1(tp, fp, fn)
    summary = {
        "system": system.name, "n": n, "failures": failures,
        "product_accuracy": round(sum(x["pred_product"] == x["gold_product"] for x in scored) / n, 3),
        "product_macro_f1": round(M.macro_f1([x["pred_product"] for x in scored], [x["gold_product"] for x in scored]), 3),
        "issue_accuracy": round(sum(x["pred_issue"] == x["gold_issue"] for x in scored) / n, 3),
        "routing_exact_match": round(sum(set(x["pred_teams"]) == set(x["gold_teams"]) for x in scored) / n, 3),
        "priority_accuracy": round(sum(x["pred_priority"] == x["gold_priority"] for x in scored) / n, 3),
        "escalation_precision": round(ep, 3), "escalation_recall": round(er, 3), "escalation_f1": round(ef, 3),
        "gold_escalation_rate": round(sum(x["gold_escalate"] for x in scored) / n, 3),
        "seconds_per_complaint": round(secs / n, 4),
    }
    if k > 1:
        summary[f"consistency_pass^{k}"] = round(sum(x["consistent"] for x in scored) / n, 3)
    if llm:
        summary["usage"] = llm.usage
    return {"summary": summary, "rows": rows}


def confusion_chart(rows: list[dict], path: pathlib.Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from copilot.policy import PRODUCTS
    short = ["Credit report", "Debt collect.", "Checking/sav.", "Credit card", "Mortgage", "Money transfer", "Student loan", "Vehicle loan"]
    m = np.zeros((len(PRODUCTS), len(PRODUCTS)), dtype=int)
    for x in rows:
        m[PRODUCTS.index(x["gold_product"]), PRODUCTS.index(x["pred_product"])] += 1
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.imshow(m, cmap="Blues")
    for i in range(len(PRODUCTS)):
        for j in range(len(PRODUCTS)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "#1f2937", fontsize=9)
    ax.set_xticks(range(len(short)), short, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(short)), short, fontsize=9)
    ax.set_xlabel("Predicted product"); ax.set_ylabel("CFPB label")
    ax.set_title(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def ablation_chart(ablations: dict, path: pathlib.Path, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = list(ablations)
    metrics = [("retrieval_recall@5", "Retrieval recall@5"), ("fact_recall", "Answer fact recall"), ("refusal_accuracy", "Refusal accuracy")]
    colors = ["#2563eb", "#16a34a", "#9333ea"]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(names) + 1.4))
    h = 0.26
    for i, ((key, label), c) in enumerate(zip(metrics, colors)):
        vals = [ablations[n][key] or 0 for n in names]
        ax.barh(y + (i - 1) * h, vals, h, label=label, color=c)
    ax.set_yticks(y, names, fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Copilot Q&A eval: ablations ({n} questions)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def write_report(qa: dict | None, tri: dict | None, backend: str) -> None:
    lines = [f"# Eval report ({backend} backend)", "", "Generated by `python -m evals.run_eval all`. Numbers below are measured, not estimated.", ""]
    if tri:
        s = tri["summary"]
        lines += ["## Triage: 200 held-out real CFPB complaints", "",
                  f"System: `{s['system']}`. Product and issue labels are CFPB's own; routing, priority and escalation labels are derived from each complaint's CFPB metadata by the written policy (`copilot/policy.py`). The system only sees the narrative and tags.", "",
                  "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s.items() if k not in ("system", "usage")]
        lines += ["", f"![confusion matrix](triage_confusion_{backend}.png)", ""]
    if qa:
        nq = next(iter(qa.values()))["summary"]["n"]
        lines += [f"## Copilot Q&A: {nq} questions, with ablations", "",
                  "Fact recall counts answerable questions only (95% bootstrap CI). Refusal recall: share of should-decline questions declined. "
                  "Over-refusal: share of answerable questions wrongly declined. Verifier support rate is the verifier's own heuristic, not an independent quality score.", "",
                  "| Config | Recall@5 | MRR | Tool P | Tool R | Fact recall (CI) | Refusal recall | Over-refusal | Verifier support | p50 ms |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, res in qa.items():
            s = res["summary"]
            lines.append(f"| {name} | {s['retrieval_recall@5']} | {s['retrieval_mrr']} | {s['tool_precision']} | {s['tool_recall']} | "
                         f"{s['fact_recall_answerable']} {tuple(s['fact_recall_answerable_ci95'])} | {s['refusal_recall']} (n={s['n_should_refuse']}) | "
                         f"{s['over_refusal_rate']} | {s['verifier_support_rate']} | {s['latency_p50_ms']} |")
        full = next(iter(qa.values()))
        lines += ["", "By category (full config):", "", "| Category | n | Fact recall | Refusal acc. |", "|---|---|---|---|"]
        lines += [f"| {c} | {v['n']} | {v['fact_recall']} | {v['refusal_accuracy']} |" for c, v in full["summary"]["by_category"].items()]
        fs = full["summary"]
        if fs.get("triage_product_acc") is not None:
            lines += ["", f"Triage questions, scored on the triage agent's structured output: product {fs['triage_product_acc']}, "
                      f"teams {fs['triage_teams_acc']}, priority {fs['triage_priority_acc']}."]
        misses = [r for r in full["rows"] if (r.get("fact_recall") is not None and r["fact_recall"] < 1) or not r["refusal_correct"]
                  or r.get("triage_teams_ok") is False or r.get("triage_priority_ok") is False]
        lines += ["", f"### Failures in the full config ({len(misses)})", ""]
        for r in misses:
            extra = f", triage teams ok {r.get('triage_teams_ok')}, priority ok {r.get('triage_priority_ok')}" if "triage_teams_ok" in r else ""
            lines.append(f"- **{r['id']}** ({r['category']}): {r['question']} (fact recall {r.get('fact_recall')}, refusal correct {r['refusal_correct']}{extra})")
        lines += ["", f"![ablations](qa_ablations_{backend}.png)", ""]
    (RESULTS / f"REPORT_{backend}.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["qa", "triage", "all"])
    ap.add_argument("--backend", default="offline", choices=["offline", "claude"])
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge on Q&A answers (needs Claude credentials)")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--k", type=int, default=1, help="repeat each triage k times to measure consistency (pass^k)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--golden", default=str(GOLDEN), help="question set (golden_qa.jsonl = dev set, blind_qa.jsonl = blind test set)")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    settings = Settings(backend=a.backend)
    qa = tri = None
    tag = ""
    if a.which in ("triage", "all"):
        tri = run_triage(settings, a.k, a.limit)
        (RESULTS / f"triage_{a.backend}.json").write_text(json.dumps(tri, indent=1))
        confusion_chart([x for x in tri["rows"] if "error" not in x], RESULTS / f"triage_confusion_{a.backend}.png", f"Product routing, {tri['summary']['system']} (n={tri['summary']['n']})")
        print(json.dumps(tri["summary"], indent=1))
    if a.which in ("qa", "all"):
        gold_path = pathlib.Path(a.golden)
        tag = "" if gold_path.name == GOLDEN.name else "_" + gold_path.stem
        items = [json.loads(l) for l in gold_path.read_text().splitlines()][: a.limit]
        for it in items:
            it.setdefault("expected_tools", [])
        judge = None
        if a.judge:
            from copilot.llm import ClaudeLLM
            judge = ClaudeLLM(settings.judge_model, effort="low")
        configs = {list(ABLATIONS)[0]: {}} if a.no_ablations else ABLATIONS
        qa = {}
        for name, opts in configs.items():
            qa[name] = asyncio.run(run_qa(settings, opts, items, judge if not qa else None))
            s = qa[name]["summary"]
            print(f"{name:<48} recall@5={s['retrieval_recall@5']} fact={s['fact_recall']} refusal={s['refusal_accuracy']} tools_R={s['tool_recall']}")
        (RESULTS / f"qa_{a.backend}{tag}.json").write_text(json.dumps(qa, indent=1))
        if len(qa) > 1:
            ablation_chart({k: v["summary"] for k, v in qa.items()}, RESULTS / f"qa_ablations_{a.backend}{tag}.png", len(items))
    if qa and tri and tag:
        write_report(None, tri, a.backend)
        write_report(qa, None, a.backend + tag)
    else:
        write_report(qa, tri, a.backend + (tag if qa else ""))
    if a.wandb:
        import wandb
        run = wandb.init(project="complaint-ops-copilot", config={"backend": a.backend, "model": settings.model})
        if tri:
            run.log({f"triage/{k}": v for k, v in tri["summary"].items() if isinstance(v, (int, float))})
        if qa:
            for name, res in qa.items():
                run.log({f"qa/{name}/{k}": v for k, v in res["summary"].items() if isinstance(v, (int, float))})
            first = next(iter(qa.values()))
            run.log({"qa/rows": wandb.Table(columns=list(first["rows"][0]), data=[[json.dumps(v) if isinstance(v, (list, dict)) else v for v in r.values()] for r in first["rows"]])})
        run.finish()


if __name__ == "__main__":
    main()

"""Write evals/regs/RESULTS.md from results.json and citation_results.json."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    r = json.loads((HERE / "results.json").read_text())
    c = json.loads((HERE / "citation_results.json").read_text())
    cfg = r["configs"]
    best = cfg["Hybrid + rerank"]
    lines = ["| Config | R@1 | R@5 | R@10 | MRR@10 | Same-paragraph R@5 | R@5 keyword | R@5 natural | p50 ms | p95 ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in cfg.items():
        kw = next(v for k, v in m.items() if k.startswith("R@5 keyword"))
        nat = next(v for k, v in m.items() if k.startswith("R@5 natural"))
        lines.append(f"| {name} | {pct(m['R@1'])} | {pct(m['R@5'])} | {pct(m['R@10'])} | {m['MRR@10']:.3f} | "
                     f"{pct(m['family R@5'])} | {pct(kw)} | {pct(nat)} | {m['p50 ms']:.0f} | {m['p95 ms']:.0f} |")
    diffs = ["| Comparison (R@5) | Difference | 95% CI |", "|---|---|---|"]
    for k, (d, lo, hi) in r["diffs R@5"].items():
        diffs.append(f"| {k} | {100 * d:+.1f} pts | {100 * lo:+.1f} to {100 * hi:+.1f} |")
    cit = ["| Planted fault | n | Blocked |", "|---|---|---|"]
    for k, v in c.items():
        if k[0] != "_":
            cit.append(f"| {k} | {v['n']} | {pct(v['rate'])}{' (kept)' if k == 'clean' else ''} |")
    d = r["decline"]
    (HERE / "RESULTS.md").write_text(f"""# Regulation search: results

Corpus: {r['corpus_chunks']:,} paragraphs of CFPB Regulations E, F, V, X and Z (rule text plus official
interpretations), downloaded from consumerfinance.gov. Dense model: {r['dense_model']}. Rerank: cross-encoder
ms-marco-MiniLM-L-6-v2 over the top 30. Blind set: 150 answerable questions written by a separate agent from the
paragraph text only, plus 25 questions the corpus can't answer. A hit counts only if it is the exact paragraph
the question was written from ("same-paragraph" also accepts another official comment on the same paragraph; it does not link a rule to its comments).

## Retrieval (blind, n=150)

{chr(10).join(lines)}

{chr(10).join(diffs)}

## Declining questions the regulations don't answer

Threshold on the top rerank score, picked on the separate dev set (40 + 10 questions) and applied unchanged:
{d['dev']['threshold']:.2f}. On the blind set it declined {pct(d['blind']['unanswerable declined'])} of the
{d['blind']['n_unanswerable']} unanswerable questions and wrongly declined
{pct(d['blind']['answerable wrongly declined'])} of the answerable ones.

## Citation check (fault injection on blind answers)

{chr(10).join(cit)}

Claims are real sentences from the gold paragraph, so "clean kept" is an easy case: an LLM that paraphrases
would trip the 70% word-overlap rule more often. That run needs an API key.
""")
    print((HERE / "RESULTS.md").read_text()[:400])


if __name__ == "__main__":
    main()

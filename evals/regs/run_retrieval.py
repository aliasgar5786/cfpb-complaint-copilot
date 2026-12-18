"""Blind retrieval ablation over 6,493 CFPB regulation paragraphs.

Configs: BM25, dense, hybrid (RRF), each with and without a cross-encoder rerank of the top 30, plus the
best config without the section-title header on each chunk. Questions: 150 answerable (blind, written by a
separate agent from the paragraph text only) + 25 the corpus can't answer. The decline threshold is picked on
the separate dev set (40 + 10) and then applied unchanged to the blind set.

python -m evals.regs.run_retrieval            -> evals/regs/results.json + RESULTS.md
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from copilot.regsearch.index import RegIndex, load_chunks

HERE = Path(__file__).parent
CONFIGS = [("BM25", "bm25", False), ("Dense", "dense", False), ("Hybrid", "hybrid", False),
           ("BM25 + rerank", "bm25", True), ("Dense + rerank", "dense", True), ("Hybrid + rerank", "hybrid", True)]


def load(name):
    return [json.loads(l) for l in open(HERE / name)]


def family(cid):
    """Loose match: official comments on the same paragraph count as one family.

    Note: this does NOT link a rule paragraph (1026-42-f-2) to its comments (1026-42-42-f-2-i-Interp-3),
    because comment ids repeat the section number. Kept as-is so the published numbers reproduce."""
    return cid.split("-Interp-")[0]


def run_config(ix, qs, mode, rerank, k=10):
    rows, lat = [], []
    for q in qs:
        t = time.perf_counter()
        hits = ix.search(q["question"], k=k, mode=mode, rerank=rerank)
        lat.append((time.perf_counter() - t) * 1000)
        ids = [h.chunk.chunk_id for h in hits]
        rank = ids.index(q["gold"]) + 1 if q["gold"] in ids else None
        frank = next((i + 1 for i, c in enumerate(ids) if q["gold"] and family(c) == family(q["gold"])), None)
        rows.append({"qid": q["qid"], "style": q["style"], "gold": q["gold"], "rank": rank, "family_rank": frank,
                     "top_score": hits[0].score if hits else None, "top": ids[:3]})
    return rows, lat


def summarize(rows, lat=None):
    a = [r for r in rows if r["gold"]]
    out = {"n": len(a)}
    for k in (1, 5, 10):
        out[f"R@{k}"] = sum(1 for r in a if r["rank"] and r["rank"] <= k) / len(a)
    out["MRR@10"] = sum(1 / r["rank"] for r in a if r["rank"]) / len(a)
    out["family R@5"] = sum(1 for r in a if r["family_rank"] and r["family_rank"] <= 5) / len(a)
    for st in ("keyword", "natural"):
        s = [r for r in a if r["style"] == st]
        out[f"R@5 {st} (n={len(s)})"] = sum(1 for r in s if r["rank"] and r["rank"] <= 5) / max(1, len(s))
    if lat:
        out["p50 ms"], out["p95 ms"] = float(np.percentile(lat, 50)), float(np.percentile(lat, 95))
    return out


def boot_diff(r1, r2, k=5, n=2000, seed=0):
    a1 = [1 if r["rank"] and r["rank"] <= k else 0 for r in r1 if r["gold"]]
    a2 = [1 if r["rank"] and r["rank"] <= k else 0 for r in r2 if r["gold"]]
    rng = random.Random(seed)
    idx = range(len(a1))
    d = sorted(np.mean([a2[i] - a1[i] for i in (rng.choices(idx, k=len(a1)))]) for _ in range(n))
    return float(np.mean(a2) - np.mean(a1)), float(d[int(0.025 * n)]), float(d[int(0.975 * n)])


def pick_threshold(rows):
    """On dev: threshold on the top rerank score that maximizes balanced accuracy of answer vs decline."""
    best = None
    for t in sorted({r["top_score"] for r in rows}):
        ans = [r for r in rows if r["gold"]]
        una = [r for r in rows if not r["gold"]]
        kept = sum(1 for r in ans if r["top_score"] >= t) / len(ans)
        declined = sum(1 for r in una if r["top_score"] < t) / len(una)
        score = (kept + declined) / 2
        if best is None or score > best[0]:
            best = (score, t, kept, declined)
    return best


def decline_stats(rows, t):
    ans = [r for r in rows if r["gold"]]
    una = [r for r in rows if not r["gold"]]
    return {"threshold": t, "unanswerable declined": sum(r["top_score"] < t for r in una) / len(una),
            "answerable wrongly declined": sum(r["top_score"] < t for r in ans) / len(ans),
            "n_unanswerable": len(una)}


def main():
    chunks = load_chunks()
    blind, dev = load("blind_questions.jsonl"), load("dev_questions.jsonl")
    ix = RegIndex(chunks, with_header=True)
    res = {"corpus_chunks": len(chunks), "dense_model": ix.dense_name, "configs": {}, "rows": {}}
    for name, mode, rr in CONFIGS:
        rows, lat = run_config(ix, blind, mode, rr)
        res["configs"][name] = summarize(rows, lat)
        res["rows"][name] = rows
        print(name, {k: round(v, 3) for k, v in res["configs"][name].items()}, flush=True)
    if "--header-ablation" in sys.argv:   # re-embeds the corpus (~20 min on 4 CPUs)
        ix_nh = RegIndex(chunks, with_header=False)
        rows, lat = run_config(ix_nh, blind, "hybrid", True)
        res["configs"]["Hybrid + rerank, no section header"] = summarize(rows, lat)
        res["rows"]["Hybrid + rerank, no section header"] = rows
        print("no header", res["configs"]["Hybrid + rerank, no section header"], flush=True)
    R = res["rows"]
    res["diffs R@5"] = {
        "Hybrid+rerank minus BM25": boot_diff(R["BM25"], R["Hybrid + rerank"]),
        "Hybrid+rerank minus Hybrid": boot_diff(R["Hybrid"], R["Hybrid + rerank"]),
        "Hybrid minus BM25": boot_diff(R["BM25"], R["Hybrid"]),
        "Hybrid minus Dense": boot_diff(R["Dense"], R["Hybrid"]),
    }
    dev_rows, _ = run_config(ix, dev, "hybrid", True)
    best = pick_threshold(dev_rows)
    res["decline"] = {"dev": {"threshold": best[1], "kept": best[2], "declined": best[3]},
                      "blind": decline_stats(R["Hybrid + rerank"], best[1])}
    print(res["decline"], flush=True)
    (HERE / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

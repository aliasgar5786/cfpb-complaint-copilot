"""Does the citation check catch wrong citations? Fault injection on real regulation sentences.

For each blind question, the true claim is the gold paragraph's best-matching sentence, cited to the gold
paragraph. Then we make it wrong in five ways and see whether check_citation() blocks it:

  number_changed      a number in the sentence is altered (e.g. 60 days -> 90 days)
  cite_random         cited to a random paragraph elsewhere in the regulations
  cite_sibling        cited to a neighbouring paragraph of the SAME section (the near miss)
  claim_from_sibling  a sentence from a neighbouring paragraph, cited to the gold paragraph
  cite_unretrieved    cited correctly but to a paragraph the search never returned

For the citation-swap faults we pretend the wrong paragraph was retrieved, so only the content check is tested.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from copilot.regsearch.answer import Claim, _best_sentences, check_citation, NUM
from copilot.regsearch.index import load_chunks

HERE = Path(__file__).parent


def main(seed=7):
    rng = random.Random(seed)
    chunks = load_chunks()
    by_id = {c.chunk_id: c for c in chunks}
    by_sec = defaultdict(list)
    for c in chunks:
        by_sec[(c.part, c.section)].append(c)
    qs = [json.loads(l) for l in open(HERE / "blind_questions.jsonl") if json.loads(l)["gold"]]
    res = defaultdict(lambda: [0, 0])

    def run(kind, claim, chunk_text, retrieved):
        c = check_citation(claim, chunk_text, retrieved)
        res[kind][0] += 1
        res[kind][1] += (not c.ok) if kind != "clean" else c.ok

    for q in qs:
        g = by_id[q["gold"]]
        sents = _best_sentences(q["question"], g.text, 1)
        if not sents:
            continue
        s = sents[0]
        sibs = [c for c in by_sec[(g.part, g.section)] if c.chunk_id != g.chunk_id]
        run("clean", Claim(s, g.chunk_id), g.text, {g.chunk_id})
        nums = NUM.findall(s)
        if nums:
            n = rng.choice(nums)
            run_ = re.search(r"\d+", n)
            bad = n[:run_.start()] + str(int(run_.group()) + rng.choice([1, 2, 5, 10, 30])) + n[run_.end():]
            changed = s.replace(n, bad, 1)
            assert changed != s
            run("number_changed", Claim(changed, g.chunk_id), g.text, {g.chunk_id})
        r = rng.choice(chunks)
        run("cite_random", Claim(s, r.chunk_id), r.text, {r.chunk_id})
        if sibs:
            sb = rng.choice(sibs)
            run("cite_sibling", Claim(s, sb.chunk_id), sb.text, {sb.chunk_id})
            ss = _best_sentences(q["question"], sb.text, 1)
            if ss and ss[0] not in g.text:
                run("claim_from_sibling", Claim(ss[0], g.chunk_id), g.text, {g.chunk_id})
        run("cite_unretrieved", Claim(s, g.chunk_id), g.text, set())
    out = {k: {"n": n, "rate": c / n} for k, (n, c) in res.items()}
    out["_note"] = "rate = share caught (blocked) for faults; share kept for clean"
    (HERE / "citation_results.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k[0] != "_":
            print(f"{k:20s} n={v['n']:4d}  {'kept' if k == 'clean' else 'caught'} {v['rate']:.1%}")


if __name__ == "__main__":
    main()

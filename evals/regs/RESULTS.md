# Regulation search: results

## Results in plain English

- **Headline:** hybrid search plus a reranker puts the right regulation paragraph in the top 5 for 82.7% of 150 blind questions, versus 66.0% for keyword search alone.
- **What it means:** about half of keyword search's misses get fixed, mostly by the reranker; the citation check then blocks 95 to 100% of planted wrong citations.
- **Compared with:** BM25 66.0%, dense 64.7%, hybrid 72.0%, BM25 + rerank 82.0%.
- **Caveat:** questions were written from the paragraph text by another agent; the decline threshold is fragile (see docs/WHAT_BROKE_hybrid_search.md).

Corpus: 6,493 paragraphs of CFPB Regulations E, F, V, X and Z (rule text plus official
interpretations), downloaded from consumerfinance.gov. Dense model: BAAI/bge-small-en-v1.5. Rerank: cross-encoder
ms-marco-MiniLM-L-6-v2 over the top 30. Blind set: 150 answerable questions written by a separate agent from the
paragraph text only, plus 25 questions the corpus can't answer. A hit counts only if it is the exact paragraph
the question was written from ("same-paragraph" also accepts another official comment on the same paragraph; it does not link a rule to its comments).

## Retrieval (blind, n=150)

| Config | R@1 | R@5 | R@10 | MRR@10 | Same-paragraph R@5 | R@5 keyword | R@5 natural | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 37.3% | 66.0% | 76.7% | 0.503 | 68.0% | 69.8% | 64.5% | 10 | 15 |
| Dense | 40.0% | 64.7% | 76.0% | 0.505 | 67.3% | 72.1% | 61.7% | 96 | 144 |
| Hybrid | 40.7% | 72.0% | 82.0% | 0.547 | 72.7% | 76.7% | 70.1% | 116 | 156 |
| BM25 + rerank | 52.7% | 82.0% | 85.3% | 0.649 | 84.0% | 81.4% | 82.2% | 905 | 1181 |
| Dense + rerank | 51.3% | 80.0% | 82.7% | 0.634 | 81.3% | 79.1% | 80.4% | 1023 | 1339 |
| Hybrid + rerank | 52.7% | 82.7% | 86.0% | 0.650 | 84.0% | 81.4% | 83.2% | 1026 | 1281 |

| Comparison (R@5) | Difference | 95% CI |
|---|---|---|
| Hybrid+rerank minus BM25 | +16.7 pts | +10.0 to +23.3 |
| Hybrid+rerank minus Hybrid | +10.7 pts | +5.3 to +16.7 |
| Hybrid minus BM25 | +6.0 pts | +0.0 to +12.7 |
| Hybrid minus Dense | +7.3 pts | +0.7 to +14.0 |

## Declining questions the regulations don't answer

Threshold on the top rerank score, picked on the separate dev set (40 + 10 questions) and applied unchanged:
0.03. On the blind set it declined 88.0% of the
25 unanswerable questions and wrongly declined
11.3% of the answerable ones.

## Citation check (fault injection on blind answers)

| Planted fault | n | Blocked |
|---|---|---|
| clean | 150 | 100.0% (kept) |
| number_changed | 85 | 95.3% |
| cite_random | 150 | 100.0% |
| cite_sibling | 150 | 98.7% |
| claim_from_sibling | 148 | 95.9% |
| cite_unretrieved | 150 | 100.0% |

Claims are real sentences from the gold paragraph, so "clean kept" is an easy case: an LLM that paraphrases
would trip the 70% word-overlap rule more often. That run needs an API key.

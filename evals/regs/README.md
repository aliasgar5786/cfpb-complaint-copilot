# Regulation search evals

## Results in plain English

- **Headline:** hybrid search plus a reranker puts the right regulation paragraph in the top 5 for 82.7% of 150 blind questions, versus 66.0% for keyword search alone.
- **What it means:** about half of keyword search's misses get fixed, mostly by the reranker; the citation check then blocks 95 to 100% of planted wrong citations.
- **Compared with:** BM25 66.0%, dense 64.7%, hybrid 72.0%, BM25 + rerank 82.0%.
- **Caveat:** questions were written from the paragraph text by another agent; the decline threshold is fragile (see docs/WHAT_BROKE_hybrid_search.md).

Files: `blind_questions.jsonl` (150 + 25), `dev_questions.jsonl` (40 + 10, used only to pick the decline threshold), `run_retrieval.py`, `citation_eval.py`, `report.py`. Full tables: [RESULTS.md](RESULTS.md).

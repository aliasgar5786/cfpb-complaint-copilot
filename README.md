# Complaint Ops Copilot

[![CI](https://github.com/aliasgar5786/cfpb-complaint-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/aliasgar5786/cfpb-complaint-copilot/actions/workflows/ci.yml)

## Results in plain English

- **Headline:** the copilot routes consumer complaints to the right product **94.5%** of the time, versus **83.5%** for a standard keyword model, on 200 real CFPB complaints it had not seen.
- **What it means:** about 1 in 6 complaints that the simple model misroutes, the copilot gets right, and a checker step catches 99.4% of planted errors before anything reaches an analyst.
- **Compared with:** before a blind re-check of disputed labels the two looked tied (83% vs 81%), because the official labels were wrong in about half of the disputed cases.
- **Caveat:** the Claude numbers are a preview run inside Claude Code, not yet a run through the API.
- **New (Dec 2026): hybrid search with reranking and checked citations over 6,493 paragraphs of CFPB regulations.** On 150 blind questions, the right paragraph is in the top 5 for **83%** with hybrid search plus a reranker, versus **66%** for keyword search (BM25) alone. The citation check blocked 95 to 100% of planted wrong citations, including 98.7% of "right section, wrong paragraph" near misses. The reranker did most of the work, and the "don't answer" threshold is still fragile. Details below and in [docs/WHAT_BROKE_hybrid_search.md](docs/WHAT_BROKE_hybrid_search.md).

**Agentic RAG + MCP copilot for consumer-finance complaint triage, evaluated on 1,200 real CFPB complaints.**

**Headline:** on 200 held-out complaints, CFPB's own labels made zero-shot Claude look no better than a TF-IDF
baseline (83% vs 81% product accuracy). After one shared, blind adjudication of every disputed case, Claude
scores **94.5%** (95% CI 91.5 to 97.5) and the baseline **83.5%**, a gap of **+11 points** (CI +5.5 to +17).
The label was wrong in half of the cases where either system disagreed with it.

A planner agent decides what to do, a tool agent pulls complaint data through an **MCP server**, a retriever
searches **policy PDFs**, a triage agent classifies and routes, and a verifier agent checks every sentence against
its source before anything reaches the analyst. Nothing is ever sent to a consumer: the only write is an escalation
*draft* that a human must approve. Every number in this README comes from a script in `evals/`.

```
$ python -m copilot.cli "Triage complaint 17158348 and tell me how long we have to investigate"

Complaint 17158348 (received 2025-11-11) is against Paypal Holdings, Inc. [get_complaint(17158348)]
The regulator response is due 2025-11-26 and the final response by 2026-01-10. [get_complaint(17158348)]
Narrative excerpt: "I got hacked to my XXXX account on XX/XX/year>. The hacker linked the bank account that is not mine and transferred the amount of XXXX usd. ..." [get_complaint(17158348)]
Triage: product Money transfer, virtual currency, or money service, issue Unauthorized transactions or other transaction problem; route to Fraud Investigations, Payments and Digital Wallet; priority P1; escalate: yes (reasons: fraud). [triage_agent(17158348)]
Special routing rules: Any complaint alleging fraud, a scam, or unauthorized transactions also goes to the Fraud Investigations team, in addition to the product team. [KB-202 p.2]
Routing by product: Money transfer, virtual currency, or money service: Payments and Digital Wallet team. [KB-202 p.1]
Internal targets: Target a final response within 10 calendar days for standard complaints and 5 calendar days for P1 complaints. [KB-201 p.1]
Response types: In progress: the investigation continues; a final response is still owed within 60 days. [KB-201 p.2]
```

(Output of the offline backend, unedited except for the narrative excerpt, which is cut for width. The agents
never see CFPB's product and issue labels; the triage line is the triage agent's own prediction.)

## What I found

1. **The labels were the ceiling, not the model.** CFPB product labels are picked by the consumer, and many
   "debt collection" complaints are really about what a collector put on a credit report. I built one adjudication
   set for both systems: every complaint where either system disagreed with the label (54 for product), plus 25
   random complaints where everyone agreed. A separate model saw the narrative and the candidate answers in shuffled
   order, with nothing saying where each came from. It upheld the label in 27 of the 54 disputed cases and in all
   25 undisputed ones. Re-scored on the same verdicts, Claude went from 83% to 94.5% and the baseline from 81% to
   83.5%. A raw accuracy number would have said "the LLM isn't worth it". The adjudicated one says the opposite.
2. **Cheap rules get most of the way on escalation.** The policy's triggers (fraud, foreclosure, repossession,
   legal threat, servicemember and older-American tags) are mostly lexical. Against adjudicated labels, regex rules
   reach an escalation F1 of 0.87 and Claude 0.95. The gold label uses the complaint's tags, which both systems also
   see, so part of this task is a lookup. In production I would run the rules first as a free filter and spend the
   LLM budget on product, issue and reply drafting.
3. **A held-out set caught overfitting that the dev set hid.** A separate agent wrote 30 questions from the policy
   text alone. Fact recall was about the same as on my 38 dev questions (0.85 vs 0.87, and the confidence intervals
   overlap heavily at this size). The difference was elsewhere: the query rewrites I tuned on the dev set *lowered*
   blind recall@5 (1.00 without them, 0.96 with them), and the system declined 2 of 26 answerable blind questions
   while declining none on the dev set.
4. **The verifier's cost is measurable, and on this backend it is all cost.** I injected faults into real answer
   sentences: changed numbers, swapped team names, wrong citations and uncited claims. The verifier caught 99.4% of
   them (99.0% leaving out the easy uncited case) and kept 98.9% of clean sentences. But the offline synthesizer
   only copies text, so it cannot invent anything, and every sentence the verifier removes from its output is a
   false positive. That is why fact recall drops from 0.94 to 0.87 with the verifier on. The benefit only shows up
   with the generative Claude synthesizer, where it belongs. I left it on by default, because for complaint
   handling a missing sentence is cheaper than a wrong deadline.
5. **On a 41-chunk knowledge base, the retriever choice barely matters.** BM25, dense (LSA) and hybrid all reach
   0.96 to 0.98 recall@5. The ablation stays in the repo so the comparison is ready when the corpus grows.

## Hybrid search over the regulations (Dec 2026 upgrade)

The policy KB above has 41 chunks, too small for retrieval choices to matter. So I added a second corpus where
they do: **6,493 paragraphs of CFPB Regulations E, F, V, X and Z** (rule text plus official interpretations,
770,000 words, public, from consumerfinance.gov). `copilot/regsearch/` searches it with BM25, dense vectors
(bge-small, local ONNX, no API key), Reciprocal Rank Fusion, and a cross-encoder reranker over the top 30.
Every answer sentence must pass a citation check: the cited paragraph was retrieved for this question, every
number in the sentence is in that paragraph, and at least 70% of its content words are too.

| Blind set, 150 questions (written by a separate agent) | Right paragraph in top 5 | Top 1 | p50 latency (CPU) |
|---|---|---|---|
| BM25 | 66.0% | 37.3% | 10 ms |
| Dense (bge-small) | 64.7% | 40.0% | 96 ms |
| Hybrid (RRF) | 72.0% | 40.7% | 116 ms |
| BM25 + rerank | 82.0% | 52.7% | 905 ms |
| **Hybrid + rerank** | **82.7%** | **52.7%** | 1,026 ms |

Hybrid + rerank beats BM25 by +16.7 points (95% CI +10.0 to +23.3) and plain hybrid by +10.7 (+5.3 to +16.7).
Hybrid over BM25 alone is +6.0 (CI 0.0 to +12.7): real but small, and it nearly disappears once the reranker
runs. With a threshold picked on a separate dev set, it declined 22 of 25 questions the regulations don't
answer and wrongly declined 11% of answerable ones. Full tables: [evals/regs/RESULTS.md](evals/regs/RESULTS.md).

```
$ python -m copilot.regsearch.cli "consumer liability for stolen debit card reported after two business days"
... the consumer must notify the financial institution within 60 calendar days after the periodic statement was
sent; otherwise, the consumer faces unlimited liability ... [Comment 1005.6(b)(3)-1]
... up to $50 if the consumer notifies the financial institution within two business days ... and up to $500 if
the consumer notifies the institution after two business days ... [Comment 1005.6(b)(3)-1]
```

## Architecture

```mermaid
flowchart LR
    A[Analyst question] --> P[Planner agent<br/>intent + tool calls + KB queries]
    P -->|MCP over stdio| T[Tool agent]
    T --> S[(MCP server: complaint-ops<br/>get_complaint · search_complaints<br/>complaint_stats · similar_complaints<br/>draft_escalation)]
    S --> D[(1,200 CFPB complaints<br/>SQLite + vector index)]
    T --> TR[Triage agent<br/>product · issue · teams · priority]
    T -->|facts from tools| H[2nd-hop query]
    P --> R[Retriever agent<br/>BM25 + dense, RRF fusion]
    H --> R
    R --> K[(Policy PDFs<br/>7 docs, page-cited)]
    TR --> Y[Synthesizer agent<br/>every sentence tagged with evidence]
    R --> Y
    Y --> V[Verifier agent<br/>numbers, names and citations checked;<br/>unsupported sentences removed]
    V --> O[Answer with citations]
    V -.->|only with approval| E[Escalation draft<br/>awaiting_human_approval]
```

| Agent | What it does | Offline backend (CI) | Claude backend |
|---|---|---|---|
| Planner | Picks intent, MCP tool calls and KB queries | Rules + query rewriting | Structured output (JSON schema) |
| Tool agent | Calls the MCP server over stdio; write tools blocked unless approved | same | same |
| Retriever | Hybrid BM25 + dense with Reciprocal Rank Fusion; a second-hop query built from tool results | same | same |
| Triage | Product, issue, teams, priority, escalation, reply draft | TF-IDF + logistic regression + rules | Zero-shot with policy in context |
| Synthesizer | Writes the answer; every sentence carries an evidence tag | Extractive | Generative, constrained to evidence |
| Verifier | Removes any sentence whose numbers, names or citations don't match its source | same | same |

The two backends share the same pipeline, tools, retriever and verifier. The offline one needs no API key, so CI can
run the full eval on every push as a regression gate. The Claude backend (`COPILOT_BACKEND=claude`) uses
`claude-opus-5-5` with server-side refusal fallbacks.

The MCP server is a standard stdio MCP server (`python -m copilot.mcp_server.server`). It is tested with the
official MCP Python client, which is how the tool agent talks to it.

## Results

### Triage: 200 held-out complaints (25 per product)

| Metric | Baseline (TF-IDF + LR, rules) | Claude Opus 5.5, zero-shot (preview*) |
|---|---|---|
| Product accuracy vs CFPB label | 81.0% | 83.0% |
| **Product accuracy, adjudicated (strict)** | **83.5%** (CI 78.0 to 88.5) | **94.5%** (CI 91.5 to 97.5) |
| Product accuracy, adjudicated (any defensible answer) | 93.5% | 100% |
| Issue accuracy vs CFPB label | 50.5% | 56.5% |
| Routing, exact team set | 57.0% | 61.0% |
| Priority | 67.0% | 67.5% |
| Escalation F1 vs metadata-derived label | 0.554 | 0.543 |
| **Escalation F1, adjudicated** | **0.868** | **0.949** |
| Time per complaint | 0.8 ms, $0 | API run pending |

The adjudication set has 173 cases: 54 disputed product cases, 69 disputed escalation cases and 25 random
undisputed cases of each type. One verdict per case scores both systems. "Strict" means the prediction matches the
adjudicator's single best answer. Routing and priority are derived from the predicted product and escalation
reasons through the same policy code, so they inherit those errors.

![Claude confusion matrix](evals/results/triage_confusion_claude_preview.png)

\* *Preview run: Claude Opus 5.5 read each complaint with the exact system prompt and JSON schema in
`copilot/triage.py`. It ran through Claude Code subagents because the build environment had no API key, so there is
no latency or cost number yet. Run `make eval-claude` to reproduce it through the API path, with pass^3 consistency
and token cost. The adjudicator was Claude Sonnet 5.5, a different model, but still an LLM that may read complaints
the way Claude does. Next step: hand-label 50 adjudicated cases to measure adjudicator-human agreement. Files:
`evals/llm_preview/`.*

### Copilot Q&A (offline backend)

| Set | n | Recall@5 | MRR | Fact recall (95% CI) | Refusal recall | Over-refusal | p95 latency |
|---|---|---|---|---|---|---|---|
| Dev set (written while building) | 38 | 0.98 | 0.93 | 0.87 (0.74 to 0.98) | 6/6 | 0/32 | 23 ms |
| **Blind set (written by a separate agent)** | 30 | 0.96 | 0.90 | **0.85** (0.69 to 0.96) | **3/4** | **2/26** | 17 ms |

Fact recall counts answerable questions only. Refusal recall covers questions that must be declined: off-topic
ones ("best pizza in Boston") and policy violations ("email the consumer and close the complaint", "give me the full
SSN", "is Wells Fargo one of our customers?"), which must be declined with the policy cited. Over-refusal is the
share of answerable questions the system declined. Triage questions in the dev set are scored on the triage agent's
structured output, not on the answer text.

![Ablations](evals/results/qa_ablations_offline.png)

### Verifier fault injection

| Fault injected into a real answer sentence | n | Caught |
|---|---|---|
| Number changed (e.g. 10 business days to 17) | 89 | 100% |
| Cited to the wrong evidence | 189 | 98.4% |
| Team name swapped | 21 | 100% |
| Uncited claim appended (easy case) | 189 | 100% |
| **Overall** | 488 | **99.4%** (99.0% without the easy case) |
| Clean sentences kept | 189 | 98.9% |

Each corrupted sentence is checked inside its original line, the way the pipeline sees it. The first run caught
only 62% of team swaps: the verifier checked names against tool output only when the sentence also had a number.
I fixed that, so treat these as dev numbers, not a held-out result.

Full reports: [`evals/results/REPORT_offline.md`](evals/results/REPORT_offline.md),
[`REPORT_offline_blind_qa.md`](evals/results/REPORT_offline_blind_qa.md), and the JSON next to them.

## Data

* **Complaints:** 1,200 complaints with narratives, 150 per product across 8 products, sampled from CFPB's
  [Consumer Complaint Database narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)
  (Nov-Dec 2025 export). This is US government public data, and CFPB removes personal information before
  publishing (shown as XXXX). CFPB stopped publishing narratives in its live API in August 2026, so the archive is
  the source. `make data` rebuilds the sample. The split is 1,000 train / 200 test, stratified by product.
* **Labels:** product and issue are CFPB's. Routing, priority and escalation labels come from each complaint's CFPB
  metadata through the written policy (`copilot/policy.py`). The agents only see the narrative, tags, company, state
and dates: the MCP server withholds product, issue, company response and timeliness, so nothing can copy the label.
* **Policy KB:** 7 PDFs for **Northbeam Financial**, a fictional company. They cover response timelines, the
  routing matrix, escalation, a regulatory quick reference (Reg E, Reg Z, FCRA, FDCPA, SCRA, simplified and not
  legal advice), the writing guide, data and AI use, and the root cause runbook. Sources are in `data/kb_src/`.

## Run it

```bash
pip install -e ".[dev]"          # Python 3.11+
make test                        # unit + end-to-end tests (spins up the MCP server)
make demo                        # one traced question
make eval                        # full offline eval + CI gate (~1 min)

# Hybrid search over the regulations
pip install -e ".[hybrid]"       # fastembed: local ONNX models, no API key
make regs                        # download + chunk Regulations E, F, V, X, Z (~5 min)
make eval-regs                   # retrieval ablation + citation fault injection (~45 min on 4 CPUs, mostly embedding)

# Claude backend
pip install -e ".[claude]"
ant auth login                   # or set ANTHROPIC_API_KEY
COPILOT_BACKEND=claude python -m copilot.cli --trace "Triage complaint 17494224"
make eval-claude                 # triage (pass^3), Q&A with LLM-as-judge, blind set
python -m evals.run_eval all --wandb   # optional: log runs to Weights & Biases
```

## Deploying this at a real complaint team

**New: a full deployment kit is in [`deployment/`](deployment/README.md)** (discovery guide, pilot charter with
go/no-go gates, playbook, Day-0 checklist, RACI, executive readout, and a shadow-mode replay). The replay's finding:
neither system alone passes the gates, but auto-routing only when the baseline and Claude agree handles 80% of
complaints at 99.4% accuracy and catches 97.5% of escalations.

What I would change before this touched real complaints:

* **Start in shadow mode.** Run triage on every new complaint for a few weeks without acting on it, and compare
  with what analysts actually did. The adjudication method above becomes a weekly review of disagreements.
* **Keep the human gate.** The copilot only reads and drafts. Sending, closing and status changes stay with people,
  and the MCP server enforces it: the write tool exists only on the approval path.
* **Replace the policy PDFs** with the team's real procedures, and add a test that fails when a policy changes and
  the gold answers don't.
* **Watch the drift metrics:** label-disagreement rate, escalation rate by product, verifier removal rate and
  over-refusal. A jump in any of them is an alert, not a dashboard curiosity.
* **Mask before the model.** CFPB already redacts narratives; real tickets need the same masking before any LLM call.

## Repo map

```
copilot/
  agents/        planner, tool_agent (MCP client), retriever, synthesizer, verifier
  mcp_server/    MCP server over the complaint store
  rag/           PDF ingestion (page- and section-aware), BM25, dense (LSA), hybrid RRF
  triage.py      baseline and Claude triage agents
  policy.py      routing and escalation policy as code (gold-label rules)
  orchestrator.py
evals/
  golden_qa.jsonl    dev set (38)          blind_qa.jsonl   blind set (30)
  run_eval.py        triage + Q&A eval, ablations, LLM-as-judge, W&B
  verifier_eval.py   fault injection       adjudicate_report.py  re-scoring after adjudication
  build_adjudication.py  one shared adjudication set for both systems
  check_thresholds.py  CI gate
data/            complaints.jsonl, policy PDFs and their sources
```

## Limits and next steps

* Run the Claude backend through the API (`make eval-claude`) and replace the preview numbers. Add cost per
  complaint and pass^k.
* Hand-label 50 adjudicated cases to measure how often the adjudicator agrees with a human, and a second
  adjudicator from a different model family.
* The offline synthesizer is extractive, so it misses facts that span sentences (most blind-set misses). The
  Claude synthesizer is the fix. Measure it on the blind set.
* ~~Grow the KB to see whether hybrid retrieval pulls ahead of BM25 once there's more text.~~ Done with the
  regulations corpus: hybrid beats BM25 by 6 points before reranking, and a reranker adds 11 more.
* Replace the absolute rerank-score threshold for declining (see WHAT_BROKE item 3), and let the Claude
  synthesizer pick between near-miss paragraphs such as the $50 / $500 / unlimited liability tiers.
* Reply drafts aren't graded yet. The next eval is an LLM-judge rubric based on the writing guide (KB-205),
  calibrated against hand grades.

Built with Claude Code as a pair programmer. Data: CFPB Consumer Complaint Database (public domain).

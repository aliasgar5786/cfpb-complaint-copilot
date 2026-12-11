# 1. Discovery guide

Goal of discovery: learn how complaints are really handled today, and write down the **baseline numbers** the pilot
will be judged against, before anyone touches the workflow. Two weeks, five to eight conversations, one data pull.

## Who to talk to

| Person | Why | Time |
|---|---|---|
| Complaint team lead (sponsor's delegate) | Owns the outcome, signs the charter | 60 min, twice |
| 2-3 intake analysts (different tenure) | They do the routing the copilot would take over | 45 min each, plus 30 min watching them work |
| Fraud Investigations lead | Receives escalations; the cost of a miss lands here | 30 min |
| Compliance / Legal | Regulatory deadlines (Reg E, FCRA, FDCPA), AI use policy (KB-206) | 45 min |
| IT owner of the case system | Data access, where an MCP server can read, audit logging | 45 min |

## Interview script (analysts)

1. Walk me through the last complaint you routed. Where did you look, in what order?
2. Which complaints take you longest to route? Which ones do you send back and forth?
3. How do you decide a complaint must be escalated? What happens when you miss one?
4. When the consumer picks the wrong product (a "debt collection" complaint that is really a credit-report
   dispute), what do you do? *Ask this one directly: the eval found CFPB's own product label was wrong in half the
   disputed cases.*
5. What would you need to see before you trusted a suggestion from software?
6. What must never be automated?

Write down exact phrases. They go into the training material and the readout.

## Data inventory

| Data | Where it lives at Northbeam | Needed for | Copilot reads it through |
|---|---|---|---|
| Complaint narrative, tags, company, dates | Case system | Triage | MCP `get_complaint` |
| Routing decision and timestamp | Case system audit log | Baseline, pilot scoring | Export (not the copilot) |
| Escalation outcome | Fraud / legal queue | Escalation recall | Export |
| Policy and procedure documents | SharePoint | RAG answers | PDF ingest (`copilot/rag/ingest.py`) |

## Baseline to capture (before the pilot)

| Metric | Definition | How to get it |
|---|---|---|
| Time to route | Received to assigned to the final team, median and p90 | Case system timestamps, last 8 weeks |
| Re-route rate | Share of complaints that change team after first assignment | Audit log |
| Missed escalations | Escalation-worthy complaints not escalated within 1 business day | Weekly sample of 50, reviewed by the team lead |
| Analyst minutes per complaint | Time spent reading and routing | 2-day time study, 3 analysts |
| On-time final response | Share answered inside the internal target (KB-201: 10 days, 5 for P1) | Case system |

Exit criteria for discovery: every baseline metric has a number and a source, the interview notes are summarised on
one page, and the sponsor agrees on which three metrics decide go/no-go.

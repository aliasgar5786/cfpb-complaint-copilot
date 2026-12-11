# 2. Pilot charter

**Sponsor:** Head of Complaint Operations. **Deployment lead:** (deployment strategist). **Team:** 4 intake analysts,
1 fraud lead, 1 compliance reviewer, 1 engineer (part-time).

## Problem and goal

Intake analysts read and route every complaint by hand. The goal is to route most complaints automatically and get
escalations to the right team faster, **without** adding misroutes or missed escalations, and without the copilot
ever contacting a consumer.

## Scope

In: triage suggestions (product, issue, teams, priority, escalation), policy Q&A for analysts, escalation drafts.
Out: anything sent to a consumer, closing or changing a complaint's status, complaints with attachments only.

## Phases

| Phase | Length | What the copilot does | What people do |
|---|---|---|---|
| Shadow | 4 weeks | Predicts on every new complaint; nobody sees it | Work as today; weekly disagreement review |
| Assist | 4 weeks | Shows its suggestion inside the case view | Analysts accept or override every suggestion |
| Auto-route (agreement only) | ongoing | Routes on its own only where baseline and Claude agree | Analysts handle the rest and spot-check 10% of auto-routes |

## Go/no-go gates (checked at the end of Shadow and again at the end of Assist)

The numbers live in [`gates.yaml`](gates.yaml) so the report code and this page never disagree.

| Gate | Threshold | Why this number |
|---|---|---|
| Auto-route accuracy | at least 95% | Matches the best human re-route rate we expect to find in discovery; to be replaced by the measured baseline |
| Escalation recall | at least 95% | A missed fraud or servicemember escalation is the costliest error |
| Missed escalations | at most 3 in the period, each with a written root cause | A rate can hide a bad week |
| Auto-routed share | at least 70% | Below this the time saved does not pay for running it |

## Human-review rules

- Product is auto-routed only when the baseline and Claude agree. Any disagreement goes to an analyst.
- Escalate if either system says escalate. False alarms cost a few minutes of the fraud lead's time; misses cost far more.
- Every escalation draft waits in `awaiting_human_approval` (enforced by the MCP server, not by a prompt).
- The verifier stays on: any answer sentence that does not match its source is removed before an analyst sees it.

## Stop rules (pause the pilot the same day)

- Any consumer-facing action taken by the copilot.
- Two missed escalations in one week.
- A misroute that breaks a regulatory deadline.
- Any personal data outside the masked narrative appearing in logs.

## What the shadow replay already says

Run on 200 held-out complaints (see [`results/SHADOW_REPORT.md`](results/SHADOW_REPORT.md)): baseline-only and
Claude-only both fail the gates; agreement routing passes all four. The gates were set with the earlier eval
results in view, on the same complaints, so the real shadow phase must confirm them on new complaints.

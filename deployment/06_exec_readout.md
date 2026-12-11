# 6. Executive readout (one page)

**To:** Head of Complaint Operations, Northbeam Financial. **Ask:** approve moving from Shadow to Assist for one
intake team for 4 weeks.

## Result

In a replay of 200 held-out complaints, routing a complaint automatically **only when two independent systems
agree** handled 80% of complaints with 1 misroute in 160 (99.4%) and caught 97.5% of escalations (2 missed of 79).
The other 40 complaints went to an analyst, as they do today. Either system on its own failed our own safety gates.

| Option | Auto-routed | Misroutes | Missed escalations | Meets gates |
|---|---|---|---|---|
| Rules + simple model only (no LLM cost) | 100% | 33 | 10 | No |
| Claude only | 100% | 11 | 4 | No |
| **Agreement routing (recommended)** | **80%** | **1** | **2** | **Yes** |

## What it would save (planning estimate, not measured)

If routing takes an analyst about 6 minutes per complaint today *(assumption, to be replaced by the discovery time
study)*, auto-routing 80% of 1,000 complaints a month frees about 80 analyst hours a month. The cost side, Claude
API spend per complaint, is still to be measured (`make eval-claude`).

## Risks and how they are handled

- **More escalation false alarms** (13 in the replay): accepted, because a miss costs more. Fraud lead agreed to review.
- **Labels we score against can be wrong:** the weekly review re-checks every disagreement by hand.
- **The gates were tuned on past data:** Assist must pass them again on 4 new weeks before auto-routing starts.
- **Nothing reaches consumers:** enforced in the MCP server, not in a prompt.

## Decision

Approve Assist for one team starting the week of the go date, with rollback to Shadow available to the team lead at any time.

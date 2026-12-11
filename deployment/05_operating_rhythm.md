# 5. Operating rhythm and RACI

## Weekly (30 minutes, during Shadow and Assist)

1. Read `SHADOW_REPORT.md` for the week: auto-routed share, misroutes, missed escalations, false alarms.
2. Go through **every** disagreement between the copilot and the analyst. For each: who was right, and why?
   This is the adjudication method from the eval, done by the team instead of a model.
3. Root-cause every missed escalation in writing.
4. Decide: change a rule, change a prompt, change a policy document, or accept the error.
5. Log product requests (pattern seen at more than one team).

## Monthly

Sponsor review: trend of the deciding metrics against baseline, cost per complaint, go/no-go for the next phase.

## RACI

| Decision or task | Deployment lead | Team lead | Analysts | Fraud lead | Compliance | Engineer | Sponsor |
|---|---|---|---|---|---|---|---|
| Baseline numbers | A/R | C | C | C | I | R (data pull) | I |
| Charter and gates | R | C | I | C | C | I | A |
| Weekly disagreement review | A | R | R | C | I | I | I |
| Prompt, rule or KB change | A | C | I | C | C (if policy) | R | I |
| Go/no-go between phases | R | C | I | C | C | I | A |
| Rollback | R | R (can trigger) | I | I | I | R | I |
| Handoff to support | A/R | C | I | I | I | C | I |

R = does it, A = owns the outcome, C = consulted, I = informed.

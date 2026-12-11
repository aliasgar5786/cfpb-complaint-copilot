# 4. Day-0 launch checklist (Assist and Auto-route switches)

## The day before

- [ ] Gates in `gates.yaml` re-checked on the latest shadow weeks; result attached to the go decision
- [ ] Sponsor's written go (email is enough), with the readout attached
- [ ] Rollback tested: setting `COPILOT_MODE=shadow` hides suggestions within 5 minutes
- [ ] MCP server write tool confirmed to require approval (`tests/` covers it; re-run on the production config)
- [ ] Analysts trained (30 minutes: what it does, how to override, how to report a bad suggestion)
- [ ] Fraud lead knows escalation volume may rise (union rule adds false alarms: 13 in the 200-complaint replay)
- [ ] On-call engineer named for launch week

## Launch day

| Time | Step | Who |
|---|---|---|
| 09:00 | Switch on for 2 analysts only | Engineer |
| 09:00-12:00 | Deployment lead sits with them; every override logged with a reason | Deployment lead |
| 12:00 | 15-minute check: any stop rule hit? any confusing suggestion? | War room |
| 13:00 | Switch on for the full team if clean | Engineer, on lead's go |
| 16:30 | Day summary to sponsor: suggestions shown, accepted, overridden, escalations | Deployment lead |

## Rollback

Any stop rule from the charter, or the team lead asking for it, rolls back to Shadow. No approval needed to roll
back. Rolling forward again needs the deployment lead and team lead to agree on the root cause.

## War room

Deployment lead (decides), team lead (analyst voice), engineer (switches and logs), fraud lead (on call for
escalation questions). One chat channel; every decision written there with a time.

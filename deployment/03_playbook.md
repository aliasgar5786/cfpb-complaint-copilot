# 3. Deployment playbook

Six stages. A stage ends only when its exit criteria are met; the deployment lead tracks dates in
[`time_to_live.csv`](time_to_live.csv). **Time to live** = charter signed to Auto-route on. Target for the first
team: 10 weeks. Each later team should be faster, because stages 1, 2 and 4 reuse this folder.

| Stage | Main work | Exit criteria | Owner | Planned length |
|---|---|---|---|---|
| 1. Discover | Interviews, data inventory, baseline ([guide](01_discovery_guide.md)) | Every baseline metric has a number and a source; sponsor picks the 3 deciding metrics | Deployment lead | 2 weeks |
| 2. Design | Charter, gates, review rules ([charter](02_pilot_charter.md)) | Charter signed by sponsor, compliance and fraud lead | Deployment lead | 1 week |
| 3. Configure | Load the team's policies into the KB, point the MCP server at the case system (read-only), set routing table | `make test` and `make eval` pass on the team's own policy questions; read-only access confirmed by IT | Engineer | 1 week (overlaps 2) |
| 4. Shadow | Run on every new complaint, weekly disagreement review ([rhythm](05_operating_rhythm.md)) | Gates pass on 4 weeks of new complaints | Deployment lead + team lead | 4 weeks |
| 5. Assist | Suggestions shown to analysts; track accept/override | Gates pass again; override reasons reviewed; analysts trained | Team lead | 4 weeks (go/no-go can come earlier) |
| 6. Auto-route and hand off | Agreement-only routing on; 10% spot-check; handoff to the support owner | Runbook owned by the support team; monitoring and stop rules live | Deployment lead to support owner | 1 week |

## Patterns to turn into product requests

Log every one-off fix. When the same fix shows up at a second team, it becomes a product request with the data
attached. Candidates already visible in this repo:

- **Consumer-picked product labels are noisy.** Half of disputed product labels were wrong. Product request: show
  the analyst *why* the copilot disagrees with the consumer's label, not only that it does.
- **Escalation is mostly a lookup.** Rules alone reach 0.87 F1. Product request: ship the rules as a free first pass
  for every customer, and sell LLM triage on product and issue.
- **Query rewrites overfit.** Tuning on the dev set hurt the blind set. Playbook rule: every new team writes its
  own blind question set before configuration starts.

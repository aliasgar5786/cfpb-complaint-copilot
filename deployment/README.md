# Deployment kit: taking the Complaint Ops Copilot live at a complaint team

The rest of this repo answers "does the copilot work?". This folder answers the question a buyer asks next: **how
would you get it live, safely, and how would we know it is working?** It is written for Northbeam Financial, the
fictional mid-size bank whose policies the copilot already uses, so every document points at real code and real
numbers in this repo.

**Headline from the shadow replay:** neither system alone clears the pilot's go/no-go gates. Routing a complaint
automatically only when the cheap baseline and Claude agree, and escalating when *either* says escalate, auto-routes
80% of complaints at 99.4% accuracy (1 misroute in 160) and catches 97.5% of escalations. The other 20% go to an
analyst. Details and caveats: [`results/SHADOW_REPORT.md`](results/SHADOW_REPORT.md).

| # | Document | What it is for | Used in stage |
|---|---|---|---|
| 1 | [Discovery guide](01_discovery_guide.md) | Interview script, data inventory and the baseline numbers to capture before anything changes | Discover |
| 2 | [Pilot charter](02_pilot_charter.md) | Scope, success criteria, human-review rules, stop rules, owners. The gates live in [`gates.yaml`](gates.yaml) | Design |
| 3 | [Deployment playbook](03_playbook.md) | Six stages with exit criteria, owners and the time-to-live target | All |
| 4 | [Day-0 launch checklist](04_launch_checklist.md) | Go-live and rollback steps, war-room roles | Launch |
| 5 | [Operating rhythm and RACI](05_operating_rhythm.md) | Weekly review of disagreements, metrics, who decides what | Run |
| 6 | [Executive readout](06_exec_readout.md) | One page for the sponsor: result, cost, decision asked for | Decide |
| - | [`shadow_mode.py`](shadow_mode.py) | Replays held-out complaints week by week and applies the charter gates | Shadow |
| - | [`time_to_live.csv`](time_to_live.csv) | Tracker for each stage's planned and actual dates | All |

```bash
python -m deployment.shadow_mode      # regenerates results/SHADOW_REPORT.md and shadow_mode.json
pytest -q tests/test_shadow_mode.py
```

What is real and what is assumed: every accuracy, recall and count in this folder comes from `shadow_mode.py` over
predictions already in `evals/results`. Staffing, minutes per complaint and dates are planning assumptions and are
labelled as such where they appear.

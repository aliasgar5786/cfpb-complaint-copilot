"""Machine-readable mirror of the routing (KB-202) and escalation (KB-203) policies.

Used for two things:
1. `reference_labels()` turns a complaint's CFPB metadata (issue, sub-issue, tags) into the
   priority / escalation / teams the policy prescribes. These are the eval's gold labels for
   routing and escalation; the agent being evaluated never sees the metadata, only the narrative.
2. The offline baseline uses TEAM_BY_PRODUCT to route after it predicts a product.
"""
from __future__ import annotations

import re

PRODUCTS = [
    "Credit reporting or other personal consumer reports",
    "Debt collection",
    "Checking or savings account",
    "Credit card",
    "Mortgage",
    "Money transfer, virtual currency, or money service",
    "Student loan",
    "Vehicle loan or lease",
]
TEAM_BY_PRODUCT = {
    PRODUCTS[0]: "Credit Bureau Disputes",
    PRODUCTS[1]: "Collections Compliance",
    PRODUCTS[2]: "Deposit Operations",
    PRODUCTS[3]: "Card Services",
    PRODUCTS[4]: "Mortgage Servicing",
    PRODUCTS[5]: "Payments and Digital Wallet",
    PRODUCTS[6]: "Student Lending",
    PRODUCTS[7]: "Auto Finance",
}
SPECIALIST_TEAMS = ["Fraud Investigations", "Military Lending Desk", "Vulnerable Customers", "Legal Review"]

FRAUD_RE = re.compile(r"fraud|scam|unauthori[sz]ed|identity theft", re.I)
P1_RE = re.compile(r"foreclos|repossess", re.I)
LEGAL_ISSUE_RE = re.compile(r"legal action|lawsuit|attorney", re.I)


def reference_labels(row: dict) -> dict:
    """Policy-derived labels from CFPB metadata (issue / sub-issue / tags)."""
    meta = f"{row['issue']} | {row['sub_issue']}"
    tags = row.get("tags", "")
    teams = {TEAM_BY_PRODUCT[row["product"]]}
    reasons = []
    if FRAUD_RE.search(meta):
        teams.add("Fraud Investigations"); reasons.append("fraud")
    if P1_RE.search(meta):
        reasons.append("foreclosure_or_repossession")
    if LEGAL_ISSUE_RE.search(meta):
        teams.add("Legal Review"); reasons.append("legal_threat")
    if "Servicemember" in tags:
        teams.add("Military Lending Desk"); reasons.append("servicemember")
    if "Older American" in tags:
        teams.add("Vulnerable Customers"); reasons.append("older_american")
    if "fraud" in reasons or "foreclosure_or_repossession" in reasons:
        priority = "P1"
    elif reasons:
        priority = "P2"
    else:
        priority = "P3"
    return {"priority": priority, "escalate": bool(reasons), "reasons": reasons, "teams": sorted(teams)}

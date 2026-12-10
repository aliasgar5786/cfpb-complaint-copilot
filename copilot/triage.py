"""Triage agent: complaint narrative -> product, issue, owning teams, priority, escalation, reply draft.

Two implementations behind the same interface so the eval can compare them:
- BaselineTriage: TF-IDF + logistic regression (numpy) trained on the train split, plus keyword
  rules for escalation. Fast, free, deterministic; the bar any LLM approach has to beat.
- ClaudeTriage: zero-shot Claude with the routing and escalation policy text in context and a
  JSON schema for the output.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from .policy import PRODUCTS, TEAM_BY_PRODUCT
from .rag.index import tokenize


@dataclass
class TriageResult:
    product: str
    issue: str
    teams: list[str]
    priority: str
    escalate: bool
    reasons: list[str] = field(default_factory=list)
    confidence: float | None = None
    reply_draft: str = ""

    def to_dict(self):
        return asdict(self)


class SoftmaxLR:
    """Multinomial logistic regression on TF-IDF features, trained with full-batch gradient descent."""

    def __init__(self, l2: float = 1e-3, lr: float = 2.0, epochs: int = 300, max_vocab: int = 6000):
        self.l2, self.lr, self.epochs, self.max_vocab = l2, lr, epochs, max_vocab

    def _feats(self, texts: list[str]) -> np.ndarray:
        x = np.zeros((len(texts), len(self.vocab)))
        for i, t in enumerate(texts):
            toks = tokenize(t)
            toks += [a + "_" + b for a, b in zip(toks, toks[1:])]
            for w, f in Counter(toks).items():
                j = self.vocab.get(w)
                if j is not None:
                    x[i, j] = 1 + math.log(f)
        x *= self.idf
        n = np.linalg.norm(x, axis=1, keepdims=True)
        n[n == 0] = 1
        return x / n

    def fit(self, texts: list[str], labels: list[str]) -> "SoftmaxLR":
        docs = []
        for t in texts:
            toks = tokenize(t)
            docs.append(set(toks + [a + "_" + b for a, b in zip(toks, toks[1:])]))
        df = Counter(w for d in docs for w in d)
        keep = [w for w, c in df.most_common() if c >= 2][: self.max_vocab]
        self.vocab = {w: i for i, w in enumerate(keep)}
        self.idf = np.array([math.log(len(texts) / df[w]) + 1 for w in keep])
        self.classes = sorted(set(labels))
        y = np.zeros((len(labels), len(self.classes)))
        y[np.arange(len(labels)), [self.classes.index(l) for l in labels]] = 1
        x = self._feats(texts)
        self.w = np.zeros((x.shape[1], len(self.classes)))
        self.b = np.zeros(len(self.classes))
        for _ in range(self.epochs):
            p = self._softmax(x @ self.w + self.b)
            g = (p - y) / len(x)
            self.w -= self.lr * (x.T @ g + self.l2 * self.w)
            self.b -= self.lr * g.sum(0)
        return self

    @staticmethod
    def _softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._softmax(self._feats(texts) @ self.w + self.b)


FRAUD_RE = re.compile(r"\b(fraud\w*|scam\w*|unauthori[sz]ed|identity theft|stolen identity|did not authori[sz]e|didn't authori[sz]e|never authori[sz]ed)\b", re.I)
P1_RE = re.compile(r"\b(foreclos\w*|repossess\w*|repo'd|sheriff sale|auction(ed)?)\b", re.I)
LEGAL_RE = re.compile(r"\b(lawsuit|sued|sue (them|you)|attorney|lawyer|legal action|court)\b", re.I)


def rule_escalation(narrative: str, tags: str) -> tuple[list[str], str]:
    reasons = []
    if FRAUD_RE.search(narrative):
        reasons.append("fraud")
    if P1_RE.search(narrative):
        reasons.append("foreclosure_or_repossession")
    if LEGAL_RE.search(narrative):
        reasons.append("legal_threat")
    if "Servicemember" in tags:
        reasons.append("servicemember")
    if "Older American" in tags:
        reasons.append("older_american")
    return reasons, priority_for(reasons)


def teams_for(product: str, reasons: list[str]) -> list[str]:
    teams = {TEAM_BY_PRODUCT.get(product, "Complaint Operations")}
    if "fraud" in reasons:
        teams.add("Fraud Investigations")
    if "servicemember" in reasons:
        teams.add("Military Lending Desk")
    if "older_american" in reasons:
        teams.add("Vulnerable Customers")
    if "legal_threat" in reasons:
        teams.add("Legal Review")
    return sorted(teams)


def priority_for(reasons: list[str]) -> str:
    return "P1" if {"fraud", "foreclosure_or_repossession"} & set(reasons) else ("P2" if reasons else "P3")


class BaselineTriage:
    name = "baseline_tfidf_lr"

    def __init__(self, train_rows: list[dict]):
        texts = [r["narrative"] for r in train_rows]
        self.product_clf = SoftmaxLR().fit(texts, [r["product"] for r in train_rows])
        self.issue_by_product: dict[str, SoftmaxLR | str] = {}
        for p in PRODUCTS:
            rs = [r for r in train_rows if r["product"] == p]
            issues = [r["issue"] for r in rs]
            if len(set(issues)) > 1:
                self.issue_by_product[p] = SoftmaxLR(epochs=200).fit([r["narrative"] for r in rs], issues)
            else:
                self.issue_by_product[p] = issues[0] if issues else ""

    def triage(self, complaint: dict) -> TriageResult:
        text = complaint["narrative"]
        pp = self.product_clf.predict_proba([text])[0]
        product = self.product_clf.classes[int(pp.argmax())]
        ic = self.issue_by_product.get(product, "")
        issue = ic if isinstance(ic, str) else ic.classes[int(ic.predict_proba([text])[0].argmax())]
        reasons, pr = rule_escalation(text, complaint.get("tags", ""))
        return TriageResult(product, issue, teams_for(product, reasons), pr, bool(reasons), reasons, float(pp.max()),
                            reply_draft="")


TRIAGE_SYSTEM = """You triage consumer financial complaints for Northbeam Financial's complaint operations team.
Use the routing and escalation policy below. Read the narrative and the tags, then classify.

POLICY:
{policy}

Rules:
- product must be exactly one of the listed products; issue must be one of the issues listed for that product.
- reasons: include "fraud" (fraud, scam or unauthorized transactions), "foreclosure_or_repossession", "legal_threat"
  (consumer mentions a lawsuit, attorney or legal action), "servicemember" and "older_american" (from tags) when they apply.
- Routing teams and priority are computed from your product and reasons by policy code, so get those right.
- reply_draft: 4-6 plain-language sentences following the writing guide: restate the concern, say what we will
  investigate, give the timeline, no promises of outcome, never ask for a full SSN or account number."""


def triage_schema(issues_by_product: dict[str, list[str]]) -> dict:
    all_issues = sorted({i for v in issues_by_product.values() for i in v})  # JSON schema can't condition on product; checked after
    return {
        "type": "object",
        "properties": {
            "product": {"type": "string", "enum": PRODUCTS},
            "issue": {"type": "string", "enum": all_issues},
            "reasons": {"type": "array", "items": {"type": "string", "enum": ["fraud", "foreclosure_or_repossession", "legal_threat", "servicemember", "older_american"]}},
            "reply_draft": {"type": "string"},
        },
        "required": ["product", "issue", "reasons", "reply_draft"],
        "additionalProperties": False,
    }


class ClaudeTriage:
    name = "claude_zero_shot"

    def __init__(self, llm, policy_text: str, train_rows: list[dict]):
        self.llm = llm
        self.issues = {p: sorted({r["issue"] for r in train_rows if r["product"] == p}) for p in PRODUCTS}
        taxonomy = "\n".join(f"- {p}: " + "; ".join(v) for p, v in self.issues.items())
        self.system = TRIAGE_SYSTEM.format(policy=policy_text) + "\n\nPRODUCTS AND ISSUES:\n" + taxonomy
        self.schema = triage_schema(self.issues)

    def triage(self, complaint: dict) -> TriageResult:
        user = f"Tags: {complaint.get('tags') or 'none'}\nCompany: {complaint.get('company')}\n\nNarrative:\n{complaint['narrative']}"
        out = self.llm.json(self.system, user, self.schema, max_tokens=8000)
        reasons = sorted(set(out["reasons"]))
        issue = out["issue"] if out["issue"] in self.issues[out["product"]] else "(invalid for product) " + out["issue"]
        # The model picks the facts (product, issue, reasons); policy code derives routing and priority from them,
        # so the three can never contradict each other.
        return TriageResult(out["product"], issue, teams_for(out["product"], reasons), priority_for(reasons), bool(reasons),
                            reasons, None, out["reply_draft"])


def load_rows(split: str | None = None) -> list[dict]:
    from .config import COMPLAINTS_PATH
    rows = [json.loads(l) for l in COMPLAINTS_PATH.read_text().splitlines()]
    return [r for r in rows if split is None or r["split"] == split]

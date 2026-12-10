from __future__ import annotations

import re

import numpy as np


def recall_at_k(retrieved_docs: list[str], expected: list[str], k: int = 5) -> float | None:
    if not expected:
        return None
    top = retrieved_docs[:k]
    return sum(d in top for d in expected) / len(expected)


def mrr(retrieved_docs: list[str], expected: list[str]) -> float | None:
    if not expected:
        return None
    for i, d in enumerate(retrieved_docs, 1):
        if d in expected:
            return 1.0 / i
    return 0.0


def set_prf(pred: set, gold: set) -> tuple[float, float]:
    p = len(pred & gold) / len(pred) if pred else (1.0 if not gold else 0.0)
    r = len(pred & gold) / len(gold) if gold else 1.0
    return p, r


def fact_recall(answer: str, groups: list[list[str]]) -> float | None:
    """Share of required facts present. Citations are stripped and matches need word boundaries,
    so "15" cannot match a date, an ID or a citation like [KB-201 p.1]."""
    if not groups:
        return None
    a = re.sub(r"\[[^\]]*\]", " ", answer.lower())
    a = re.sub(r"\s+", " ", a)

    def hit(alt: str) -> bool:
        return re.search(r"(?<![\w-])" + re.escape(alt.lower()) + r"(?![\w-])", a) is not None

    return sum(any(hit(alt) for alt in g) for g in groups) / len(groups)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean."""
    vals = np.array([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, len(vals)), replace=True).mean(1)
    return (round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3))


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else 0.0


def prf1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def macro_f1(pred: list[str], gold: list[str]) -> float:
    labels = sorted(set(gold))
    f1s = []
    for l in labels:
        tp = sum(p == l and g == l for p, g in zip(pred, gold))
        fp = sum(p == l and g != l for p, g in zip(pred, gold))
        fn = sum(p != l and g == l for p, g in zip(pred, gold))
        f1s.append(prf1(tp, fp, fn)[2])
    return float(np.mean(f1s))

"""Three retrievers over the same chunks, so the eval can compare them.

- BM25: lexical; great for exact identifiers like "EF-2040" or "KI-12".
- LSA: dense vectors from TF-IDF + truncated SVD (pure numpy, no model download).
  Catches paraphrases ("stuck return" ~ "Pending Ack"). Swap in any embedding model by
  implementing `encode()`.
- Hybrid: Reciprocal Rank Fusion of the two.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .ingest import Chunk

STOP = set("""a an and are as at be by can do does for from has have how i if in is it its of on or our should
that the their then there this to was we what when which who why will with you your me my any all after before
not no more than into per only own same so up out long much many need tell know get best good like also just make way
take still say says said please thank thanks hi hello""".split())
SYNONYMS = {"respons": "respond", "respon": "respond", "repo": "repossess"}
TOKEN_RE = re.compile(r"[A-Za-z]+-\d+|\d+(?:\.\d+)+|[A-Za-z0-9]+")


def stem(t: str) -> str:
    """Tiny suffix stripper (respond/response/responding -> respon). Leaves IDs and numbers alone."""
    if len(t) <= 4 or any(c.isdigit() for c in t):
        return t
    for suf, rep in (("ations", "at"), ("ation", "at"), ("ions", ""), ("ion", ""), ("ies", "y"), ("ing", ""), ("ed", ""), ("ses", "s"), ("es", ""), ("ly", ""), ("e", ""), ("s", "")):
        if t.endswith(suf) and len(t) - len(suf) >= 4 and not t.endswith("ss"):
            return t[: len(t) - len(suf)] + rep
    return t


def tokenize(text: str) -> list[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(text)]
    out = [stem(t) for t in toks if t not in STOP and len(t) > 1]
    return [SYNONYMS.get(t, t) for t in out]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out[i] = s
        return out


class LSA:
    def __init__(self, chunks: list[Chunk], dim: int = 32):
        self.chunks = chunks
        docs = [tokenize(c.text) for c in chunks]
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        df = Counter(t for d in docs for t in set(d))
        self.idf = np.array([math.log(len(docs) / df[t]) + 1 for t in sorted(self.vocab)])
        x = np.stack([self._tfidf(d) for d in docs])
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        self.proj = vt[: min(dim, len(s))].T  # vocab -> latent
        self.emb = self._norm(x @ self.proj)

    def _tfidf(self, toks: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, f in Counter(toks).items():
            if t in self.vocab:
                v[self.vocab[t]] = 1 + math.log(f)
        v *= self.idf
        n = np.linalg.norm(v)
        return v / n if n else v

    @staticmethod
    def _norm(m: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(m, axis=-1, keepdims=True)
        n[n == 0] = 1
        return m / n

    def encode(self, text: str) -> np.ndarray:
        return self._norm(self._tfidf(tokenize(text)) @ self.proj)

    def scores(self, query: str) -> np.ndarray:
        return self.emb @ self.encode(query)


class Retriever:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid", rrf_k: int = 60):
        self.chunks, self.mode, self.rrf_k = chunks, mode, rrf_k
        self.bm25 = BM25(chunks)
        self.lsa = LSA(chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if self.mode == "bm25":
            s = self.bm25.scores(query)
        elif self.mode == "lsa":
            s = self.lsa.scores(query)
        else:
            s = np.zeros(len(self.chunks))
            for comp in (self.bm25.scores(query), self.lsa.scores(query)):
                order = np.argsort(-comp)
                for r, i in enumerate(order):
                    if comp[i] > 0:
                        s[i] += 1.0 / (self.rrf_k + r + 1)
        order = [i for i in np.argsort(-s) if s[i] > 0][:k]
        return [Hit(self.chunks[i], float(s[i]), r + 1) for r, i in enumerate(order)]

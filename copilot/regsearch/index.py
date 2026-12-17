"""Retrieval over ~thousands of regulation paragraphs: BM25, dense, hybrid (RRF), and cross-encoder rerank.

Dense and rerank use small open models through fastembed (ONNX, CPU, no API key):
  dense   BAAI/bge-small-en-v1.5        (384-d)
  rerank  Xenova/ms-marco-MiniLM-L-6-v2 (cross-encoder)
Without fastembed installed, dense falls back to the repo's LSA vectors so tests and CI still run.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..rag.index import BM25, LSA

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data/regs/chunks.jsonl.gz"
CACHE = ROOT / "data/regs/cache"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@dataclass
class RegChunk:
    chunk_id: str
    reg: str
    part: str
    section: str
    section_title: str
    label: str
    cite: str
    kind: str
    text: str

    def header(self) -> str:
        return f"{self.reg}, {self.section_title}, {self.cite}"

    def doc(self, with_header: bool = True) -> str:
        return f"{self.header()}. {self.text}" if with_header else self.text


def load_chunks(path: Path = CHUNKS) -> list[RegChunk]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [RegChunk(**json.loads(l)) for l in f if l.strip()]


@dataclass
class RHit:
    chunk: RegChunk
    score: float
    rank: int


class _Doc:  # adapter so the repo's BM25/LSA can index RegChunks
    def __init__(self, text):
        self.text = text


class DenseEncoder:
    def __init__(self, model: str = DENSE_MODEL):
        from fastembed import TextEmbedding
        self.name, self.m = model, TextEmbedding(model)

    def encode_docs(self, texts, max_chars: int = 1500, batch: int = 256):
        """Paragraphs are cut to ~1,500 characters (about the model's 512-token window anyway)."""
        out = []
        for i in range(0, len(texts), batch):
            out += list(self.m.passage_embed([t[:max_chars] for t in texts[i:i + batch]], batch_size=64))
            print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}", flush=True)
        return np.array(out, dtype=np.float32)

    def encode_query(self, q):
        return np.array(list(self.m.query_embed([q]))[0], dtype=np.float32)


class Reranker:
    def __init__(self, model: str = RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.name, self.m = model, TextCrossEncoder(model)

    def scores(self, query, docs):
        return np.array(list(self.m.rerank(query, docs)), dtype=np.float32)


class RegIndex:
    """mode: bm25 | dense | hybrid. rerank: re-score the top `pool` candidates with the cross-encoder."""

    def __init__(self, chunks: list[RegChunk], with_header: bool = True, dense: str = "auto"):
        """dense: "auto" (fastembed if installed, else LSA), "model" (fastembed or fail), "lsa"."""
        self.chunks, self.with_header = chunks, with_header
        docs = [c.doc(with_header) for c in chunks]
        self.bm25 = BM25([_Doc(d) for d in docs])
        self.encoder = None
        if dense in ("auto", "model"):
            try:
                self.encoder = DenseEncoder()
            except Exception:  # noqa: BLE001  (fastembed not installed or model not downloadable)
                if dense == "model":
                    raise
        if self.encoder:
            self.emb = self._cached_embeddings(docs)
        else:
            self.lsa = LSA([_Doc(d) for d in docs], dim=128)
        self._reranker = None

    @property
    def dense_name(self):
        return self.encoder.name if self.encoder else "LSA (fallback)"

    def _cached_embeddings(self, docs):
        key = hashlib.sha1(("\n".join(docs) + self.encoder.name).encode()).hexdigest()[:12]
        f = CACHE / f"emb-{key}.npy"
        if f.exists():
            return np.load(f).astype(np.float32)
        e = self.encoder.encode_docs(docs)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, e.astype(np.float16))
        return e

    def reranker(self):
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def dense_scores(self, q):
        if self.encoder:
            v = self.encoder.encode_query(q)
            return self.emb @ (v / np.linalg.norm(v))
        return self.lsa.scores(q)

    def search(self, q: str, k: int = 10, mode: str = "hybrid", rerank: bool = False, pool: int = 30,
               rrf_k: int = 60) -> list[RHit]:
        if mode == "bm25":
            s = self.bm25.scores(q)
        elif mode == "dense":
            s = self.dense_scores(q)
        else:
            s = np.zeros(len(self.chunks))
            for comp in (self.bm25.scores(q), self.dense_scores(q)):
                for r, i in enumerate(np.argsort(-comp)[:200]):
                    s[i] += 1.0 / (rrf_k + r + 1)
        cand = [int(i) for i in np.argsort(-s)[: max(k, pool if rerank else k)]]
        if rerank:
            rs = self.reranker().scores(q, [self.chunks[i].doc(True)[:2000] for i in cand])
            order = np.argsort(-rs)
            cand, sc = [cand[j] for j in order], [float(rs[j]) for j in order]
        else:
            sc = [float(s[i]) for i in cand]
        return [RHit(self.chunks[i], sc[r], r + 1) for r, i in enumerate(cand[:k])]

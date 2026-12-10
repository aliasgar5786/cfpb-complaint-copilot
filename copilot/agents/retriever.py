"""Retriever agent: runs the planner's KB queries and fuses the results."""
from __future__ import annotations

from ..rag.index import Retriever
from .types import Evidence


class RetrieverAgent:
    def __init__(self, retriever: Retriever, top_k: int = 5):
        self.retriever, self.top_k = retriever, top_k

    def run(self, queries: list[str]) -> list[tuple]:
        # Reciprocal Rank Fusion across the planner's queries (+ the second-hop query).
        # Each query's best hit is always kept, so a narrow query (e.g. the policy check) is never drowned out.
        fused: dict[str, list] = {}
        firsts: list[str] = []
        for q in queries:
            hits = self.retriever.search(q, self.top_k * 2)
            if hits and hits[0].chunk.chunk_id not in firsts:
                firsts.append(hits[0].chunk.chunk_id)
            for h in hits:
                entry = fused.setdefault(h.chunk.chunk_id, [h.chunk, 0.0])
                entry[1] += 1.0 / (60 + h.rank)
        ranked = sorted(fused.values(), key=lambda x: -x[1])
        keep = {cid for cid in firsts[: self.top_k]}
        for c, _ in ranked:
            if len(keep) >= self.top_k:
                break
            keep.add(c.chunk_id)
        return [tuple(v) for v in ranked if v[0].chunk_id in keep]

    @staticmethod
    def to_evidence(hits, start: int) -> list[Evidence]:
        return [
            Evidence(f"E{start + i}", "kb", c.cite, c.text, s, doc_id=c.doc_id)
            for i, (c, s) in enumerate(hits)
        ]

"""Hybrid Policy Retriever combining FAISS cosine similarity and normalized BM25."""

from dataclasses import dataclass
from typing import Any

from orderpulse.rag.embedder import EmbedderProtocol
from orderpulse.rag.index import PolicyIndex


@dataclass(frozen=True)
class RetrievedClause:
    """Structured retrieval result returned by HybridRetriever."""

    clause_id: str
    policy_source: str
    section: str
    text: str
    max_credit_inr: float | None
    score: float
    is_mock: bool
    metadata: dict[str, str]


class HybridRetriever:
    """Hybrid retriever: ``score = alpha * cosine_sim + (1 - alpha) * norm_bm25``."""

    def __init__(
        self,
        index: PolicyIndex,
        embedder: EmbedderProtocol,
        alpha: float = 0.7,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.alpha = alpha

    def search(
        self,
        query: str,
        top_k: int = 3,
        filters: dict[str, str] | None = None,
        alpha: float | None = None,
    ) -> list[RetrievedClause]:
        """Retrieve top-k policy clauses matching ``query`` with optional metadata filters."""
        if not query.strip() or not self.index.clauses:
            return []

        w = self.alpha if alpha is None else alpha
        q_emb = self.embedder.encode([query])[0]
        sem_scores = self.index.search_semantic(q_emb, k=len(self.index.clauses))
        bm25_scores = self.index.search_bm25(query)

        scored: list[tuple[float, int]] = []
        seen_ids: set[str] = set()
        for idx, clause in enumerate(self.index.clauses):
            if filters and any(clause.metadata.get(k) != v for k, v in filters.items()):
                continue
            if clause.clause_id in seen_ids:
                continue
            seen_ids.add(clause.clause_id)
            cos_sim = sem_scores.get(idx, 0.0)
            bm25_norm = float(bm25_scores[idx])
            hybrid = w * cos_sim + (1.0 - w) * bm25_norm
            scored.append((hybrid, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[RetrievedClause] = []
        for score, idx in scored[:top_k]:
            c = self.index.clauses[idx]
            results.append(
                RetrievedClause(
                    clause_id=c.clause_id,
                    policy_source=c.policy_source,
                    section=c.section,
                    text=c.text,
                    max_credit_inr=c.max_credit_inr,
                    score=round(score, 4),
                    is_mock=c.is_mock,
                    metadata=c.metadata,
                )
            )
        return results

    def to_dicts(self, results: list[RetrievedClause]) -> list[dict[str, Any]]:
        """Convert RetrievedClause objects to plain dictionaries for tool/API output."""
        return [
            {
                "clause_id": r.clause_id,
                "section": r.section,
                "text": r.text,
                "max_credit_inr": r.max_credit_inr,
                "score": r.score,
                "is_mock": r.is_mock,
            }
            for r in results
        ]

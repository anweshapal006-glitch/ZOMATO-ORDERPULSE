"""RAG evaluation framework: Recall@3, MRR, latency, and alpha sensitivity."""

import time
from dataclasses import dataclass

from orderpulse.rag.retriever import HybridRetriever


@dataclass(frozen=True)
class EvalQuery:
    """Labelled policy retrieval evaluation query."""

    query: str
    expected_clause_id: str
    language: str = "en"


MOCK_EVAL_QUERIES: tuple[EvalQuery, ...] = (
    EvalQuery("My food arrived 30 minutes late", "CX-REF-2.3", "en"),
    EvalQuery("bhai 40 min late ho gaya order", "CX-REF-2.3", "hinglish"),
    EvalQuery("Khana bilkul thanda aaya", "COLD-1.1", "hinglish"),
    EvalQuery("One item is missing and gravy spilled in bag", "ITEM-1.2", "en"),
    EvalQuery("They delivered the wrong order completely", "WRONG-1.3", "en"),
    EvalQuery("I am a Zomato Gold member and my order is late", "GOLD-1.4", "en"),
    EvalQuery("Customer has 6 refund claims in last 30 days", "FRAUD-3.1", "en"),
    EvalQuery("Order value is ₹3200 and customer wants ₹600 credit", "ESC-4.1", "en"),
)


def evaluate_retriever(
    retriever: HybridRetriever,
    queries: tuple[EvalQuery, ...] = MOCK_EVAL_QUERIES,
    alphas: tuple[float, ...] = (0.0, 0.5, 0.7, 1.0),
    top_k: int = 3,
) -> dict[float, dict[str, float]]:
    """Evaluate Recall@k, MRR, and mean latency across alpha values."""
    report: dict[float, dict[str, float]] = {}
    n = max(1, len(queries))
    for alpha in alphas:
        hits = 0
        rr_sum = 0.0
        total_ms = 0.0
        for q in queries:
            t0 = time.perf_counter()
            res = retriever.search(q.query, top_k=top_k, alpha=alpha)
            total_ms += (time.perf_counter() - t0) * 1000.0
            ids = [r.clause_id for r in res]
            if q.expected_clause_id in ids:
                hits += 1
                rr_sum += 1.0 / (ids.index(q.expected_clause_id) + 1)
        report[alpha] = {
            f"recall@{top_k}": round(hits / n, 4),
            "mrr": round(rr_sum / n, 4),
            "mean_latency_ms": round(total_ms / n, 2),
        }
    return report

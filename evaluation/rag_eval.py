"""RAG evaluation script: builds/loads index and reports Recall@3, MRR, and latency."""

import json
from pathlib import Path

from orderpulse.config import settings
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.evaluator import evaluate_retriever
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever


def main() -> None:
    """Build (if needed) and evaluate HybridRetriever on mock or official policies."""
    policies_dir = settings.policies_dir if settings.policies_dir.exists() else Path("data/mock_policies")
    index_dir = settings.artifacts_dir / "index"
    embedder = PolicyEmbedder(device="cpu")

    if (index_dir / "faiss.index").exists():
        idx = PolicyIndex.load(index_dir)
    else:
        idx = PolicyIndex.build(policies_dir, embedder)
        idx.save(index_dir)

    retriever = HybridRetriever(idx, embedder, alpha=0.7)
    report = evaluate_retriever(retriever)
    print(json.dumps({"policies_dir": str(policies_dir), "results": report}, indent=2))


if __name__ == "__main__":
    main()

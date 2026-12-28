"""End-to-end agent evaluation script measuring latency and guardrail compliance."""

import json
from pathlib import Path

from orderpulse.agent.graph import build_resolution_graph, run_resolution_agent
from orderpulse.agent.guardrails import AuditLedger
from orderpulse.agent.tools import AgentToolbox, InMemoryOrderStore
from orderpulse.config import settings
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever


def main() -> None:
    """Run sample end-to-end agent cases and print decisions and latencies."""
    index_dir = settings.artifacts_dir / "index"
    embedder = PolicyEmbedder(device="cpu")
    idx = PolicyIndex.load(index_dir) if (index_dir / "faiss.index").exists() else PolicyIndex.build(Path("data/mock_policies"), embedder)
    retriever = HybridRetriever(idx, embedder, alpha=0.7)
    store = InMemoryOrderStore(
        orders={
            "ZMT-BLR-1": {
                "order_id": "ZMT-BLR-1",
                "status": "delivered",
                "order_value_inr": 500.0,
                "is_gold_member": False,
                "promised_eta_min": 30,
                "actual_delivery_min": 55,
                "refund_count_30d": 0,
            }
        }
    )
    graph = build_resolution_graph(AgentToolbox(store, retriever), AuditLedger(Path("artifacts/eval_audit.jsonl")))
    res = run_resolution_agent(graph, "ZMT-BLR-1", "CUS-1", "My food arrived 25 minutes late")
    print(json.dumps({"decision": res["decision"], "credit_inr": res["credit_inr"], "latency_ms": res["latency_ms"]}, indent=2))


if __name__ == "__main__":
    main()

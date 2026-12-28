"""Application state and FastAPI dependency injection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orderpulse.agent.graph import build_resolution_graph
from orderpulse.agent.guardrails import AuditLedger
from orderpulse.agent.tools import AgentToolbox, InMemoryOrderStore
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.models.dataset import FeaturePreprocessor
from orderpulse.models.network import OrderPulseNet
from orderpulse.models.registry import ModelRegistry
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever

logger = get_logger(__name__)


@dataclass
class AppContainer:
    """Holds initialized model, RAG, agent graph, and audit ledger."""

    model: OrderPulseNet | None = None
    preprocessor: FeaturePreprocessor | None = None
    calibration: dict[str, Any] = field(default_factory=dict)
    model_version: str = settings.model_version
    retriever: HybridRetriever | None = None
    agent_graph: Any = None
    audit_ledger: AuditLedger = field(default_factory=lambda: AuditLedger(Path("artifacts/audit_log.jsonl")))
    init_errors: list[str] = field(default_factory=list)


container = AppContainer()


def init_app_container(target: AppContainer | None = None) -> AppContainer:
    """Initialize model and RAG dependencies once at startup, capturing errors gracefully."""
    c = target or container
    c.init_errors.clear()

    # 1. Load model registry if available
    try:
        registry = ModelRegistry(base_dir=settings.artifacts_dir / "models")
        model, prep, _, cal = registry.load(settings.model_version, device="cpu")
        c.model = model
        c.preprocessor = prep
        c.calibration = cal
    except Exception as exc:
        msg = f"Model artifact load failed: {exc}"
        logger.warning("model_init_skipped", error=msg)
        c.init_errors.append(msg)

    # 2. Load RAG index if available
    try:
        index_dir = settings.artifacts_dir / "index"
        if (index_dir / "faiss.index").exists():
            idx = PolicyIndex.load(index_dir)
            embedder = PolicyEmbedder(device="cpu", local_files_only=True)
            embedder.encode(["warmup"])
            c.retriever = HybridRetriever(idx, embedder, alpha=0.7)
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
                    },
                    "ZMT-BLR-ONTIME": {
                        "order_id": "ZMT-BLR-ONTIME",
                        "status": "in_transit",
                        "order_value_inr": 400.0,
                        "is_gold_member": False,
                        "promised_eta_min": 30,
                        "actual_delivery_min": 35,
                        "refund_count_30d": 0,
                    },
                }
                if settings.dev_mock_mode
                else {}
            )
            toolbox = AgentToolbox(store=store, retriever=c.retriever)
            c.agent_graph = build_resolution_graph(toolbox, c.audit_ledger)
    except Exception as exc:
        msg = f"RAG index load failed: {exc}"
        logger.warning("rag_init_skipped", error=msg)
        c.init_errors.append(msg)

    return c


def get_container() -> AppContainer:
    """FastAPI dependency returning the initialized AppContainer."""
    return container

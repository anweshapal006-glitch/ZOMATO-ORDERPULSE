"""Customer support tools for the OrderPulse LangGraph agent."""

from decimal import Decimal
from typing import Any, Protocol

from orderpulse.agent.guardrails import compute_capped_refund
from orderpulse.rag.retriever import HybridRetriever


class OrderStoreProtocol(Protocol):
    """Protocol for looking up order and ticket context."""

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Return order dictionary or None if not found."""
        ...

    def create_ticket(self, order_id: str, reason: str) -> str:
        """Create a support/escalation ticket and return ticket_id."""
        ...


class InMemoryOrderStore:
    """Lightweight in-memory order store for development and testing."""

    def __init__(self, orders: dict[str, dict[str, Any]] | None = None) -> None:
        self.orders = orders or {}
        self.tickets: list[dict[str, str]] = []

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self.orders.get(order_id)

    def create_ticket(self, order_id: str, reason: str) -> str:
        ticket_id = f"TKT-{10000000 + len(self.tickets) + 1}"
        self.tickets.append({"ticket_id": ticket_id, "order_id": order_id, "reason": reason})
        return ticket_id


class AgentToolbox:
    """Encapsulates the 7 Phase 5 agent tools backed by OrderStore and HybridRetriever."""

    def __init__(self, store: OrderStoreProtocol, retriever: HybridRetriever) -> None:
        self.store = store
        self.retriever = retriever

    def get_order_details(self, order_id: str) -> dict[str, Any] | None:
        """Fetch sanitized order details (excluding sensitive PII)."""
        order = self.store.get_order(order_id)
        if order is None:
            return None
        return {
            "order_id": order["order_id"],
            "status": order.get("status", "in_transit"),
            "order_value_inr": float(order.get("order_value_inr", 0.0)),
            "is_gold_member": bool(order.get("is_gold_member", False)),
            "promised_eta_min": int(order.get("promised_eta_min", 30)),
            "actual_delivery_min": int(order.get("actual_delivery_min", 30)),
            "refund_count_30d": int(order.get("refund_count_30d", 0)),
        }

    def get_delivery_status(self, order_id: str) -> str:
        """Return current delivery status for ``order_id``."""
        order = self.store.get_order(order_id)
        return str(order.get("status", "unknown")) if order else "not_found"

    def get_rider_location(self, order_id: str) -> dict[str, Any]:
        """Return coarse zone-level rider status without exposing exact personal coordinates."""
        order = self.store.get_order(order_id)
        if not order:
            return {"status": "not_found"}
        return {"zone_id": order.get("zone_id", "UNKNOWN"), "status": order.get("status", "in_transit")}

    def calculate_delay(self, order_id: str) -> dict[str, Any]:
        """Compute delay_min and sla_breach (> 10 min) for ``order_id``."""
        order = self.store.get_order(order_id)
        if not order:
            return {"delay_min": 0, "sla_breach": False}
        promised = int(order.get("promised_eta_min", 30))
        actual = int(order.get("actual_delivery_min", 30))
        delay = actual - promised
        return {"delay_min": delay, "sla_breach": delay > 10}

    def retrieve_policy(self, query: str, filters: dict[str, str] | None = None) -> list[dict[str, Any]]:
        """Retrieve relevant policy clauses using HybridRetriever."""
        results = self.retriever.search(query=query, top_k=3, filters=filters)
        return self.retriever.to_dicts(results)

    def calculate_refund_eligibility(
        self,
        order_id: str,
        policies: list[dict[str, Any]],
        requested_credit_inr: float | None = None,
    ) -> dict[str, Any]:
        """Determine policy-grounded refund eligibility using Decimal arithmetic."""
        order = self.store.get_order(order_id)
        if not order:
            return {"eligible": False, "credit_inr": 0.0, "escalate": True, "reason": "order_not_found"}

        delay_info = self.calculate_delay(order_id)
        if delay_info["delay_min"] <= 15:
            return {"eligible": False, "credit_inr": 0.0, "escalate": False, "reason": "delay_within_threshold"}

        caps = [Decimal(str(p["max_credit_inr"])) for p in policies if p.get("max_credit_inr") is not None]
        clause_cap = max(caps) if caps else None

        req_dec = Decimal(str(requested_credit_inr)) if requested_credit_inr is not None else None
        credit, escalate, reason = compute_capped_refund(
            order_value_inr=Decimal(str(order.get("order_value_inr", 0.0))),
            is_gold_member=bool(order.get("is_gold_member", False)),
            clause_cap_inr=clause_cap,
            refund_count_30d=int(order.get("refund_count_30d", 0)),
            requested_credit_inr=req_dec,
        )
        return {
            "eligible": (not escalate) and credit > Decimal("0"),
            "credit_inr": float(credit),
            "escalate": escalate,
            "reason": reason,
        }

    def create_support_ticket(self, order_id: str, reason: str) -> str:
        """Create a support ticket in the store."""
        return self.store.create_ticket(order_id, reason)

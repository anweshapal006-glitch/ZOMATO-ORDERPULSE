"""Typed AgentState for the OrderPulse LangGraph workflow."""

from typing import Any, Literal, TypedDict

ActionType = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]


class AgentState(TypedDict, total=False):
    """State passed between LangGraph nodes."""

    request_id: str
    order_id: str
    customer_id: str
    customer_message: str
    order_details: dict[str, Any] | None
    delay_info: dict[str, Any]
    retrieved_policies: list[dict[str, Any]]
    eligibility: dict[str, Any]
    decision: ActionType
    credit_inr: float
    guardrail_flags: list[str]
    escalation_reason: str | None
    final_response: str
    step_count: int
    is_terminated: bool
    latency_ms: float

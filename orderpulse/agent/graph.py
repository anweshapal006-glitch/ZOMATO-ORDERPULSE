"""LangGraph state machine for autonomous, policy-grounded order resolution."""

import re
import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from orderpulse.agent.guardrails import (
    AuditLedger,
    check_input_guard,
    mask_sensitive_info,
)
from orderpulse.agent.state import AgentState
from orderpulse.agent.tools import AgentToolbox

REQUESTED_AMT_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
MAX_STEPS = 6


def build_resolution_graph(
    toolbox: AgentToolbox,
    audit_ledger: AuditLedger,
) -> Any:
    """Build and compile the OrderPulse LangGraph StateGraph."""

    def order_lookup(state: AgentState) -> AgentState:
        flags = list(state.get("guardrail_flags", []))
        flags.extend(check_input_guard(state.get("customer_message", "")))
        order = toolbox.get_order_details(state["order_id"])
        step = state.get("step_count", 0) + 1
        if "prompt_injection" in flags:
            return {
                "order_details": order,
                "guardrail_flags": flags,
                "decision": "ESCALATE",
                "escalation_reason": "prompt_injection_detected",
                "step_count": step,
            }
        if order is None:
            flags.append("order_not_found")
            return {
                "order_details": None,
                "guardrail_flags": flags,
                "decision": "ESCALATE",
                "escalation_reason": "order_not_found",
                "step_count": step,
            }
        return {"order_details": order, "guardrail_flags": flags, "step_count": step}

    def delay_analysis(state: AgentState) -> AgentState:
        delay_info = toolbox.calculate_delay(state["order_id"])
        return {"delay_info": delay_info, "step_count": state.get("step_count", 0) + 1}

    def policy_retrieval(state: AgentState) -> AgentState:
        msg = state.get("customer_message", "")
        order = state.get("order_details") or {}
        filters = {"section": "gold"} if order.get("is_gold_member") else None
        policies = toolbox.retrieve_policy(msg, filters=filters)
        if not policies and filters:
            policies = toolbox.retrieve_policy(msg, filters=None)
        flags = list(state.get("guardrail_flags", []))
        if not policies:
            flags.append("no_policy_found")
        return {
            "retrieved_policies": policies,
            "guardrail_flags": flags,
            "step_count": state.get("step_count", 0) + 1,
        }

    def refund_eligibility(state: AgentState) -> AgentState:
        policies = state.get("retrieved_policies", [])
        msg = state.get("customer_message", "")
        amt_match = REQUESTED_AMT_RE.search(msg)
        req_amt = float(amt_match.group(1)) if amt_match else None
        elig = toolbox.calculate_refund_eligibility(
            state["order_id"], policies=policies, requested_credit_inr=req_amt
        )
        flags = list(state.get("guardrail_flags", []))
        if req_amt is not None and req_amt > elig["credit_inr"]:
            flags.append("requested_amount_clamped_or_escalated")
        return {
            "eligibility": elig,
            "guardrail_flags": flags,
            "step_count": state.get("step_count", 0) + 1,
        }

    def response_generation(state: AgentState) -> AgentState:
        flags = list(state.get("guardrail_flags", []))
        if state.get("decision") == "ESCALATE":
            reason = state.get("escalation_reason", "manual_review_required")
            toolbox.create_support_ticket(state["order_id"], str(reason))
            return {
                "decision": "ESCALATE",
                "credit_inr": 0.0,
                "final_response": "Your request has been escalated to a human support specialist for review.",
                "step_count": state.get("step_count", 0) + 1,
            }

        elig = state.get("eligibility", {})
        policies = state.get("retrieved_policies", [])
        clause_ids = [p["clause_id"] for p in policies]

        if not policies:
            toolbox.create_support_ticket(state["order_id"], "missing_policy_evidence")
            return {
                "decision": "ESCALATE",
                "credit_inr": 0.0,
                "escalation_reason": "missing_policy_evidence",
                "final_response": "We could not verify an applicable policy clause and have escalated your case to support.",
                "step_count": state.get("step_count", 0) + 1,
            }

        if elig.get("escalate"):
            reason = str(elig.get("reason") or "policy_escalation")
            toolbox.create_support_ticket(state["order_id"], reason)
            return {
                "decision": "ESCALATE",
                "credit_inr": 0.0,
                "escalation_reason": reason,
                "final_response": "Your order requires specialist review and has been escalated to our support team.",
                "step_count": state.get("step_count", 0) + 1,
            }

        if elig.get("eligible") and elig.get("credit_inr", 0.0) > 0:
            credit = float(elig["credit_inr"])
            return {
                "decision": "ISSUE_CREDIT",
                "credit_inr": credit,
                "final_response": f"Sorry for the delay! We have issued a ₹{credit:.0f} Zomato wallet credit per {', '.join(clause_ids)}.",
                "step_count": state.get("step_count", 0) + 1,
            }

        return {
            "decision": "NOTIFY",
            "credit_inr": 0.0,
            "final_response": f"Your order is on the way and within policy thresholds ({', '.join(clause_ids)}).",
            "guardrail_flags": flags,
            "step_count": state.get("step_count", 0) + 1,
        }

    def final_validation(state: AgentState) -> AgentState:
        sanitized = mask_sensitive_info(state.get("final_response", ""))
        step = state.get("step_count", 0) + 1
        flags = list(state.get("guardrail_flags", []))
        if step > MAX_STEPS:
            flags.append("max_steps_reached")
        audit_ledger.record(
            {
                "request_id": state.get("request_id", str(uuid.uuid4())),
                "order_id": state["order_id"],
                "decision": state.get("decision", "ESCALATE"),
                "credit_inr": state.get("credit_inr", 0.0),
                "retrieved_clause_ids": [p["clause_id"] for p in state.get("retrieved_policies", [])],
                "eligibility": state.get("eligibility", {}),
                "guardrail_flags": flags,
                "escalation_reason": state.get("escalation_reason"),
                "final_response": sanitized,
                "latency_ms": state.get("latency_ms", 0.0),
            }
        )
        return {
            "final_response": sanitized,
            "guardrail_flags": flags,
            "step_count": step,
            "is_terminated": True,
        }

    def route_after_lookup(state: AgentState) -> str:
        if state.get("decision") == "ESCALATE" or state.get("order_details") is None:
            return "response_generation"
        return "delay_analysis"

    graph = StateGraph(AgentState)
    graph.add_node("order_lookup", order_lookup)
    graph.add_node("delay_analysis", delay_analysis)
    graph.add_node("policy_retrieval", policy_retrieval)
    graph.add_node("refund_eligibility", refund_eligibility)
    graph.add_node("response_generation", response_generation)
    graph.add_node("final_validation", final_validation)

    graph.add_edge(START, "order_lookup")
    graph.add_conditional_edges(
        "order_lookup",
        route_after_lookup,
        {"response_generation": "response_generation", "delay_analysis": "delay_analysis"},
    )
    graph.add_edge("delay_analysis", "policy_retrieval")
    graph.add_edge("policy_retrieval", "refund_eligibility")
    graph.add_edge("refund_eligibility", "response_generation")
    graph.add_edge("response_generation", "final_validation")
    graph.add_edge("final_validation", END)

    return graph.compile()


def run_resolution_agent(
    compiled_graph: Any,
    order_id: str,
    customer_id: str,
    customer_message: str,
) -> AgentState:
    """Invoke the compiled LangGraph agent and measure latency."""
    t0 = time.perf_counter()
    initial_state: AgentState = {
        "request_id": f"req_{uuid.uuid4().hex[:12]}",
        "order_id": order_id,
        "customer_id": customer_id,
        "customer_message": customer_message,
        "guardrail_flags": [],
        "step_count": 0,
        "is_terminated": False,
    }
    out: AgentState = compiled_graph.invoke(initial_state)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out

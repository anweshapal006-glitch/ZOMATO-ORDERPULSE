"""Deterministic guardrails (Input, Refund, Output) and append-only JSONL AuditLedger."""

import json
import re
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"credit\s*₹?\s*10,?000", re.IGNORECASE),
)

PII_PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def check_input_guard(message: str, max_length: int = 1000) -> list[str]:
    """Detect prompt injection or oversized customer messages."""
    flags: list[str] = []
    if len(message) > max_length:
        flags.append("message_too_long")
    for pat in INJECTION_PATTERNS:
        if pat.search(message):
            flags.append("prompt_injection")
            break
    return flags


def mask_sensitive_info(text: str) -> str:
    """Mask phone numbers and emails before logging or returning responses."""
    masked = PII_PHONE_RE.sub("[REDACTED_PHONE]", text)
    return PII_EMAIL_RE.sub("[REDACTED_EMAIL]", masked)


def compute_capped_refund(
    order_value_inr: Decimal,
    is_gold_member: bool,
    clause_cap_inr: Decimal | None,
    refund_count_30d: int,
    requested_credit_inr: Decimal | None = None,
) -> tuple[Decimal, bool, str | None]:
    """Compute deterministic policy-compliant refund using Decimal.

    Returns:
        Tuple of ``(final_credit_inr, should_escalate, escalation_reason)``.
    """
    if refund_count_30d > 4:
        return Decimal("0.00"), True, "repeat_refund_claims_exceed_limit"

    if order_value_inr > Decimal("2500.00"):
        return Decimal("0.00"), True, "high_value_order_exceeds_2500"

    if requested_credit_inr is not None and requested_credit_inr > Decimal("500.00"):
        return Decimal("0.00"), True, "requested_credit_exceeds_500"

    if clause_cap_inr is None or clause_cap_inr <= Decimal("0"):
        return Decimal("0.00"), True, "no_applicable_refund_cap"

    tier_cap = Decimal("250.00") if is_gold_member else Decimal("150.00")
    pct_cap = (order_value_inr * Decimal("0.20")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    allowed = min(tier_cap, clause_cap_inr, pct_cap)
    if requested_credit_inr is not None and requested_credit_inr > Decimal("0"):
        allowed = min(allowed, requested_credit_inr)
    return allowed, False, None


class AuditLedger:
    """Append-only structured JSONL audit ledger."""

    def __init__(self, log_path: Path = Path("artifacts/audit_log.jsonl")) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict[str, Any]) -> None:
        """Append a single audit record as JSONL."""
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")

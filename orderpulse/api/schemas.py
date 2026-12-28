"""Pydantic v2 request and response schemas for the OrderPulse FastAPI service."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Health check response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    model_loaded: bool
    rag_loaded: bool
    dev_mock_mode: bool


class PredictRequest(BaseModel):
    """Validated order features for delivery delay and SLA breach prediction."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=3, max_length=64)
    restaurant_id: str = Field(default="RST-00000")
    zone_id: str = Field(default="BLR-Z000")
    rider_id: str = Field(default="RD-000")
    city: str = Field(default="BLR")
    weather: str = Field(default="Sunny")
    traffic_density: str = Field(default="Medium")
    vehicle_type: str = Field(default="motorcycle")
    distance_km: float = Field(gt=0.0, le=100.0)
    promised_eta_min: int = Field(ge=15, le=90)
    order_value_inr: float = Field(gt=0.0, le=50000.0, default=380.0)
    multiple_deliveries: int = Field(ge=0, le=5, default=0)
    is_festival: bool = False
    kitchen_note: str = Field(default="", max_length=500)


class PredictResponse(BaseModel):
    """Prediction response from OrderPulseNet."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    order_id: str
    predicted_delay_min: float
    breach_probability: float
    model_version: str


class ResolveRequest(BaseModel):
    """Customer complaint resolution request."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=3, max_length=64)
    customer_id: str = Field(min_length=3, max_length=64, default="CUS-UNKNOWN")
    customer_message: str = Field(min_length=1, max_length=1000)


class ResolveResponse(BaseModel):
    """Autonomous order-resolution response."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    order_id: str
    decision: str
    credit_inr: float
    customer_response: str
    escalated: bool
    policy_clause_ids: list[str]
    guardrail_flags: list[str]


class AuditRecordResponse(BaseModel):
    """Sanitized audit record returned by GET /api/v1/audit/{request_id}."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    order_id: str
    timestamp: str
    decision: str
    credit_inr: float
    retrieved_clause_ids: list[str]
    guardrail_flags: list[str]
    escalation_reason: str | None
    final_response: str
    latency_ms: float
    extra: dict[str, Any] = Field(default_factory=dict)

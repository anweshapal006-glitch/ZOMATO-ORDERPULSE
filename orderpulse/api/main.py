"""FastAPI application for OrderPulse."""

import asyncio
import json
import math
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import pandas as pd
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from orderpulse.agent.graph import run_resolution_agent
from orderpulse.api.deps import AppContainer, get_container, init_app_container
from orderpulse.api.schemas import (
    AuditRecordResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ResolveRequest,
    ResolveResponse,
)
from orderpulse.config import settings
from orderpulse.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load model and RAG index once on startup."""
    configure_logging()
    init_app_container()
    yield


app = FastAPI(
    title="Zomato OrderPulse API",
    version="0.1.0",
    description="Delivery Risk Intelligence & Autonomous Order-Resolution Agent",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Sanitize unexpected errors so stack traces are never exposed."""
    logger.error("unhandled_api_error", error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


@app.get("/health", response_model=HealthResponse)
async def health(c: Annotated[AppContainer, Depends(get_container)]) -> HealthResponse:
    """Return application health and dependency status."""
    model_ok = c.model is not None and c.preprocessor is not None
    rag_ok = c.retriever is not None and c.agent_graph is not None
    return HealthResponse(
        status="ok" if (model_ok and rag_ok) else "degraded",
        model_loaded=model_ok,
        rag_loaded=rag_ok,
        dev_mock_mode=settings.dev_mock_mode,
    )


def _run_model_inference(c: AppContainer, req: PredictRequest) -> tuple[float, float]:
    assert c.model is not None and c.preprocessor is not None
    df = pd.DataFrame([req.model_dump()])
    cats, dense = c.preprocessor.transform(df)
    cats_t = {k: torch.as_tensor(v, dtype=torch.long) for k, v in cats.items()}
    dense_t = torch.as_tensor(dense, dtype=torch.float32)
    text_t = torch.zeros((1, c.preprocessor.contract.text_emb_dim), dtype=torch.float32)
    with torch.no_grad():
        delay_t, logit_t = c.model(cats_t, dense_t, text_t)
    temp = float(c.calibration.get("temperature", 1.0))
    prob = 1.0 / (1.0 + math.exp(-float(logit_t.item()) / max(temp, 1e-3)))
    return round(float(delay_t.item()), 2), round(prob, 4)


@app.post("/api/v1/predict", response_model=PredictResponse)
async def predict(
    req: PredictRequest,
    c: Annotated[AppContainer, Depends(get_container)],
) -> PredictResponse:
    """Predict delivery delay and calibrated SLA breach probability."""
    if c.model is None or c.preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model artifact is not loaded.",
        )
    req_id = f"req_{uuid.uuid4().hex[:12]}"
    delay_min, prob = await asyncio.to_thread(_run_model_inference, c, req)
    return PredictResponse(
        request_id=req_id,
        order_id=req.order_id,
        predicted_delay_min=delay_min,
        breach_probability=prob,
        model_version=c.model_version,
    )


@app.post("/api/v1/resolve", response_model=ResolveResponse)
async def resolve(
    req: ResolveRequest,
    c: Annotated[AppContainer, Depends(get_container)],
) -> ResolveResponse:
    """Resolve a customer complaint using the LangGraph agent."""
    if c.agent_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Resolution agent is not initialized.",
        )
    state = await asyncio.to_thread(
        run_resolution_agent,
        c.agent_graph,
        req.order_id,
        req.customer_id,
        req.customer_message,
    )
    policies = state.get("retrieved_policies", [])
    clause_ids = [str(p["clause_id"]) for p in policies]

    # Safety: in production mode, never allow non-escalated credit from mock policies
    decision = str(state.get("decision", "ESCALATE"))
    credit_inr = float(state.get("credit_inr", 0.0))
    flags = list(state.get("guardrail_flags", []))
    if not settings.dev_mock_mode and any(p.get("is_mock") for p in policies):
        decision = "ESCALATE"
        credit_inr = 0.0
        flags.append("mock_policy_blocked_in_prod")

    return ResolveResponse(
        request_id=str(state.get("request_id", "")),
        order_id=req.order_id,
        decision=decision,
        credit_inr=credit_inr,
        customer_response=str(state.get("final_response", "")),
        escalated=(decision == "ESCALATE"),
        policy_clause_ids=clause_ids,
        guardrail_flags=flags,
    )


@app.get("/api/v1/audit/{request_id}", response_model=AuditRecordResponse)
async def get_audit_record(
    request_id: str,
    c: Annotated[AppContainer, Depends(get_container)],
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuditRecordResponse:
    """Return a sanitized audit record protected by X-API-Key authentication."""
    if x_api_key != settings.audit_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    log_path = c.audit_ledger.log_path
    if not log_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audit record not found.")

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec: dict[str, Any] = json.loads(line)
            if rec.get("request_id") == request_id:
                return AuditRecordResponse(
                    request_id=str(rec["request_id"]),
                    order_id=str(rec["order_id"]),
                    timestamp=str(rec["timestamp"]),
                    decision=str(rec["decision"]),
                    credit_inr=float(rec.get("credit_inr", 0.0)),
                    retrieved_clause_ids=list(rec.get("retrieved_clause_ids", [])),
                    guardrail_flags=list(rec.get("guardrail_flags", [])),
                    escalation_reason=rec.get("escalation_reason"),
                    final_response=str(rec.get("final_response", "")),
                    latency_ms=float(rec.get("latency_ms", 0.0)),
                )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audit record not found.")

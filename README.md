# Zomato OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse is an end-to-end AI/ML system that predicts food-delivery delays and calibrated SLA breach probabilities, retrieves applicable delivery/compensation policies via hybrid RAG, and autonomously resolves customer complaints using a LangGraph agent with deterministic guardrails and an append-only audit ledger.

## Architecture
```mermaid
flowchart LR
    C[Customer Complaint] --> API[FastAPI Backend]
    API --> OL[Order Lookup & Risk Prediction]
    OL --> RAG[Hybrid Policy RAG: MiniLM + FAISS + BM25]
    RAG --> LG[LangGraph Resolution Agent]
    LG --> GR[Deterministic Guardrails]
    GR --> AUD[JSONL Audit Ledger]
```

- **Data & Features (`orderpulse/data/`, `orderpulse/features/`)**: Vectorized cleaning, India coordinate repair, midnight rollover fix, Haversine distance, temporal/IPL features, leakage-safe rolling windows (`closed='left'`), chronological 70/15/15 split, Parquet persistence.
- **Deep Learning & Calibration (`orderpulse/models/`)**: Multi-input, multi-task PyTorch `OrderPulseNet` (entity embeddings + standardized dense features + 384-dim text projection), Huber + weighted BCE loss, LightGBM/Linear/Logistic baselines, validation temperature scaling, ECE, cost-based threshold optimization, versioned `ModelRegistry`.
- **Hybrid Policy RAG (`orderpulse/rag/`)**: Clause-aware Markdown parser, `paraphrase-multilingual-MiniLM-L12-v2` L2-normalized embeddings, FAISS `IndexFlatIP` + `BM25Okapi`, `score = alpha * cosine + (1 - alpha) * norm_bm25`.
- **LangGraph Agent & Guardrails (`orderpulse/agent/`)**: 6-node `StateGraph`, `Decimal` refund caps (₹150 non-Gold, ₹250 Gold, 20% order value, repeat-claim & high-value escalation), prompt-injection filter, PII masking, JSONL `AuditLedger`.
- **FastAPI Backend (`orderpulse/api/`)**: `GET /health`, `POST /api/v1/predict`, `POST /api/v1/resolve`, `GET /api/v1/audit/{request_id}` (`X-API-Key` protected), Swagger UI at `/docs`.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

## Running the Pipeline & Server
```powershell
# 1. Data pipeline (requires data/raw/orders_base.csv from Kaggle)
python -m orderpulse.features.pipeline

# 2. Train OrderPulseNet + baselines
python -m orderpulse.models.trainer

# 3. Build & evaluate Hybrid RAG index
python -m evaluation.rag_eval

# 4. Start FastAPI server
uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Docker
```powershell
docker compose up --build
```

## Tests & Quality Checks
```powershell
python -m ruff check .
python -m pytest -v
python -m mypy --strict orderpulse
```

## Development-Mode Limitations
- `data/raw/orders_base.csv` (Kaggle Food Delivery Dataset) is not included; real model training is pending until downloaded.
- Official 12 mentor SOP files in `data/policies/` are not included; development uses clearly labelled mock policies in `data/mock_policies/`. When `DEV_MOCK_MODE=false`, mock policies are blocked from issuing credits.

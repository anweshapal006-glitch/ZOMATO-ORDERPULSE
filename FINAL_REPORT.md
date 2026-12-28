# Zomato OrderPulse — Final Project Report

## 1. Implemented Features
- **Data & Feature Pipeline (`orderpulse/data/`, `orderpulse/features/`)**: Vectorized cleaning, India coordinate repair, midnight rollover fix, Haversine distance, temporal/IPL features, leakage-safe rolling windows (`closed='left'`), `merge_asof` rider speed, chronological 70/15/15 split, Parquet persistence.
- **Deep Learning & Calibration (`orderpulse/models/`)**: `OrderPulseNet` (entity embeddings + standardized dense features + 384-dim text projection, Huber + weighted BCE loss), Linear/Logistic/LightGBM baselines, validation temperature scaling, ECE, cost-based threshold optimization, versioned `ModelRegistry`.
- **Hybrid Policy RAG (`orderpulse/rag/`)**: Clause-aware Markdown parser, `paraphrase-multilingual-MiniLM-L12-v2` embeddings, FAISS `IndexFlatIP` + `BM25Okapi`, hybrid scoring (`alpha * cosine + (1 - alpha) * norm_bm25`).
- **LangGraph Agent & Guardrails (`orderpulse/agent/`)**: 6-node `StateGraph`, `Decimal` refund caps, prompt-injection detection, PII masking, append-only JSONL `AuditLedger`.
- **FastAPI Backend (`orderpulse/api/`)**: `/health`, `/api/v1/predict`, `/api/v1/resolve`, `/api/v1/audit/{request_id}` (`X-API-Key` protected), CORS, sanitized error handling.

## 2. Actual Measured Results
- **Test Suite (`python -m pytest -q`)**: **29 passed, 0 failed, 0 skipped** in a single process (15.82s).
- **Static Analysis**: `ruff check .` passed (0 errors); `mypy --strict orderpulse` passed (0 errors in 37 source files).
- **Live FastAPI Verification**:
  - `GET /health`: `200 OK` (`model_loaded: false`, `rag_loaded: true`, `dev_mock_mode: true`)
  - `GET /docs`: `200 OK`
  - `POST /api/v1/resolve`: `200 OK` (`decision: "ISSUE_CREDIT"`, `credit_inr: 100.0`)
  - **Warm `/api/v1/resolve` Benchmark (10 consecutive requests after 77 ms warm-up, MiniLM + FAISS initialized once at startup)**:
    - Latencies (ms): `45, 48, 49, 95, 50, 47, 51, 62, 55, 54`
    - Mean: `55.6 ms` | Median: `50.5 ms` | P95: `95 ms` | Min: `45 ms` | Max: `95 ms`
  - `GET /api/v1/audit/{request_id}`: `200 OK` (with `X-API-Key: dev-audit-key`)
- **Offline Agent Eval (`python -m evaluation.agent_eval` with `local_files_only=True`)**: `19,838.81 ms` (down from `67,187.72 ms` before `local_files_only=True`).
- **Hybrid RAG (`python -m evaluation.rag_eval` on `data/mock_policies` with `paraphrase-multilingual-MiniLM-L12-v2`)**:
  - `alpha = 0.0` (BM25): Recall@3 = `0.75`, MRR = `0.625`, latency = `38.91 ms`
  - `alpha = 0.5`: Recall@3 = `0.75`, MRR = `0.6875`, latency = `43.84 ms`
  - `alpha = 0.7`: Recall@3 = `0.75`, MRR = `0.6875`, latency = `38.67 ms`
  - `alpha = 1.0` (Dense): Recall@3 = `0.875`, MRR = `0.75`, latency = `73.81 ms`

## 3. Remaining Limitations & Blockers
- **Kaggle Dataset (`data/raw/orders_base.csv`)**: Not present; real-data model training (`make data`, `make train`, `evaluation.model_eval`) has not been executed.
- **Official SOPs (`data/policies/`)**: Not present; development uses `data/mock_policies/`.
- **Docker**: `docker` CLI is not installed on this machine; container build/startup remains untested locally.

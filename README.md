

```markdown
# Low-Latency Real-Time Fraud Inference Microservice

A production-grade, containerized fraud risk scoring microservice built with **LightGBM**, **ONNX Runtime**, **Async FastAPI**, **Redis**, **Docker Compose**, **Locust**, and **Evidently AI**.

Designed to demonstrate low-latency tabular inference, real-time user velocity feature engineering, schema validation, load testing, and automated data drift monitoring.

---

## Architecture

```text
                        ┌──────────────────────────────────────────────┐
                        │          FastAPI (4 Uvicorn Workers)         │
                        │              Pydantic v2 Schema              │
                        └──────────────────────┬───────────────────────┘
                                               │
                 ┌─────────────────────────────┼─────────────────────────────┐
                 ▼                             ▼                             ▼
┌────────────────────────────────┐ ┌───────────────────────┐ ┌──────────────────────────────┐
│   Async Redis Feature Store    │ │     ONNX Runtime      │ │   FastAPI BackgroundTasks    │
│  (redis.asyncio, 24h TTL)      │ │  (lgbm_fraud.onnx)    │ │   (Off-Path Async Logging)   │
│  - tx_count_prev               │ │  - zipmap=False       │ │  - data/production_logs.csv  │
│  - amt_to_avg_ratio            │ │  - intra_op_threads=1 │ └──────────────┬───────────────┘
└────────────────────────────────┘ └───────────────────────┘                │
                                                                            ▼
                                                             ┌──────────────────────────────┐
                                                             │    Evidently AI Drift Report │
                                                             │    (DataDriftPreset HTML)    │
                                                             └──────────────────────────────┘

```

---

## Model & Latency Benchmarks

### 1. Model Performance

* **Dataset:** IEEE-CIS Fraud Detection (`train_transaction.csv`)
* **Validation Strategy:** Strict time-based 80/20 split on `TransactionDT` (prevents temporal data leakage)
* **Imbalance Handling:** `class_weight="balanced"`
* **Features (11):** `TransactionAmt`, `ProductCD_code`, `card1`, `card2`, `card3`, `card5`, `addr1`, `C1`, `D1`, `tx_count_prev`, `amt_to_avg_ratio`
* **Test Metrics:**
* **ROC-AUC:** `0.8352`
* **PR-AUC:** `0.4199`



### 2. Offline Inference Latency (10,000 Single-Row Inferences, CPU)

| Runtime | p50 Latency | p95 Latency | p99 Latency |
| --- | --- | --- | --- |
| Native LightGBM (`lgbm_fraud.pkl`) | 1.046 ms | 1.793 ms | 3.436 ms |
| **ONNX Runtime (`lgbm_fraud.onnx`)** | **0.026 ms** | **0.044 ms** | **0.055 ms** |

* **Result:** **97.6% reduction in p95 single-request inference latency.**
* **Single-Request End-to-End API Latency (FastAPI + Redis + ONNX):** `~1.15 ms`

### 3. Load Testing (Locust)

Tested against the Dockerized 4-worker Uvicorn API + Redis stack using 100 concurrent simulated users (`load_tests/locustfile.py`):

* **Concurrent Users:** 100 (spawn rate: 20/sec, duration: 60s)
* **Throughput:** `[Insert Locust RPS]` req/sec
* **End-to-End p95 Latency:** `[Insert Locust p95]` ms
* **Error Rate:** `0%`

---

## Repository Structure

```text
fraud-inference-service/
├── app/
│   ├── main.py                  # Async FastAPI app, lifespan (ONNX + Redis), /predict & /health
│   ├── schemas.py               # Pydantic v2 TransactionRequest & RiskResponse models
│   └── feature_store.py         # Async Redis velocity feature lookup & atomic pipeline update
├── src/
│   ├── train_export.py          # IEEE-CIS feature engineering, LightGBM training & ONNX export
│   ├── benchmark_onnx.py        # 10,000-row latency benchmark (LightGBM vs. ONNX Runtime)
│   └── monitor_drift.py         # Evidently AI DataDriftPreset HTML report generator
├── load_tests/
│   └── locustfile.py            # Locust load test simulating returning users & random amounts
├── models/
│   ├── lgbm_fraud.pkl           # Baseline LightGBM model
│   └── lgbm_fraud.onnx          # Production ONNX artifact (zipmap=False)
├── data/
│   └── reference_sample.parquet # 10k-row training reference slice for drift detection
├── Dockerfile                   # Python 3.11-slim image running 4 Uvicorn workers
├── docker-compose.yml           # Orchestrates FastAPI service + Redis 7 Alpine
├── requirements.txt
└── README.md

```

---

## Quickstart

### 1. Start the Microservice (Docker Compose)

```bash
docker compose up --build

```

* **Swagger UI:** `http://localhost:8000/docs`
* **Health Check:** `http://localhost:8000/health`

### 2. Send a Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionAmt": 250.5,
    "ProductCD": "W",
    "card1": 13926,
    "card2": 321,
    "card3": 150,
    "card5": 226,
    "addr1": 315,
    "C1": 1,
    "D1": 14
  }'

```

**Sample Response:**

```json
{
  "fraud_probability": 0.44343,
  "is_fraud": false,
  "tx_count_prev": 5.0,
  "amt_to_avg_ratio": 1.0,
  "latency_ms": 1.155
}

```

*(Sending repeated requests for the same `card1` dynamically updates `tx_count_prev` and `amt_to_avg_ratio` in Redis.)*

---

## Reproducing Training, Benchmarks & Drift Monitoring

### 1. Train & Export to ONNX

Download the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset (`train_transaction.csv`), place it in your local data directory, and run:

```bash
python src/train_export.py
python src/benchmark_onnx.py

```

### 2. Run Locust Load Test

With Docker Compose running, execute in a separate terminal:

```bash
pip install locust
locust -f load_tests/locustfile.py --host http://localhost:8000 --headless -u 100 -r 20 --run-time 60s

```

### 3. Generate Evidently AI Data Drift Report

After generating live traffic, compare `data/production_logs.csv` against `data/reference_sample.parquet`:

```bash
pip install evidently
python src/monitor_drift.py

```

Open `data/drift_report.html` in a browser to inspect feature-level distribution shifts.

---

## Key Engineering Decisions

* **Disabled `ZipMap` during ONNX export (`zipmap=False`):** Returns raw NumPy probability arrays instead of Python dictionaries, eliminating serialization overhead on every inference.
* **Thread Contention Control (`intra_op_num_threads=1`):** Prevents ONNX Runtime threads from fighting over CPU cores across 4 concurrent Uvicorn workers.
* **Non-Blocking Redis Velocity Store:** Uses `redis.asyncio` pipelines with a 24-hour TTL so per-user velocity features are fetched and updated without blocking the FastAPI event loop.
* **Off-Path Logging:** Uses FastAPI `BackgroundTasks` so prediction logging never adds I/O latency to `/predict`.

## Known Limitations & Production Next Steps

* **Concurrent CSV Logging:** Under high multi-worker concurrency (4 Uvicorn workers), appending to a shared local CSV can cause interleaved rows; in production, background tasks should push events to a **Redis Stream** or **Kafka** topic.
* **Static Threshold:** Currently uses a fixed `0.5` fraud probability threshold; production systems should calibrate thresholds based on chargeback cost vs. false-positive review cost.

---

## Author

**Sanket Gawate** — [GitHub](https://www.google.com/search?q=https://github.com/SanketGawate01)

```

```
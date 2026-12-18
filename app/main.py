import csv
import os
import time
from contextlib import asynccontextmanager
import numpy as np
import onnxruntime as ort
from fastapi import BackgroundTasks, FastAPI
from app.feature_store import RedisFeatureStore
from app.schemas import PRODUCT_MAP, RiskResponse, TransactionRequest

LOG_FILE = "data/production_logs.csv"
FEATURE_NAMES = [
    "TransactionAmt", "ProductCD_code", "card1", "card2", "card3",
    "card5", "addr1", "C1", "D1", "tx_count_prev", "amt_to_avg_ratio",
]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load ONNX model & Redis pool once
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    state["ort_session"] = ort.InferenceSession("models/lgbm_fraud.onnx", sess_options=sess_opts)
    state["input_name"] = state["ort_session"].get_inputs()[0].name
    state["feature_store"] = RedisFeatureStore(os.getenv("REDIS_URL", "redis://localhost:6379/0"))

    os.makedirs("data", exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(FEATURE_NAMES + ["fraud_prob"])
    yield
    # Shutdown
    await state["feature_store"].close()


app = FastAPI(title="Low-Latency Fraud Inference API", lifespan=lifespan)


def log_prediction(features: list[float], prob: float):
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow(features + [prob])


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=RiskResponse)
async def predict(tx: TransactionRequest, background_tasks: BackgroundTasks):
    t0 = time.perf_counter()

    # 1. Fetch & update velocity features from Redis
    tx_count_prev, amt_to_avg_ratio = await state["feature_store"].get_and_update_velocity(
        tx.card1, tx.TransactionAmt
    )

    # 2. Build 11-feature float32 vector
    features = [
        tx.TransactionAmt,
        PRODUCT_MAP[tx.ProductCD],
        tx.card1,
        tx.card2,
        tx.card3,
        tx.card5,
        tx.addr1,
        tx.C1,
        tx.D1,
        tx_count_prev,
        amt_to_avg_ratio,
    ]
    input_tensor = np.array([features], dtype=np.float32)

    # 3. ONNX Inference
    outputs = state["ort_session"].run(None, {state["input_name"]: input_tensor})
    fraud_prob = float(outputs[1][0][1])  # Probability of class 1

    # 4. Async background logging for Evidently AI drift detection
    background_tasks.add_task(log_prediction, features, fraud_prob)

    latency_ms = (time.perf_counter() - t0) * 1000
    return RiskResponse(
        fraud_probability=round(fraud_prob, 5),
        is_fraud=fraud_prob >= 0.5,
        tx_count_prev=tx_count_prev,
        amt_to_avg_ratio=round(amt_to_avg_ratio, 4),
        latency_ms=round(latency_ms, 3),
    )
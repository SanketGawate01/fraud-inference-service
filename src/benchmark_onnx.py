import time
import joblib
import numpy as np
import onnxruntime as ort

# Load models
lgbm_model = joblib.load("models/lgbm_fraud.pkl")

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 1  # Multi-worker FastAPI ke liye zaroori
ort_session = ort.InferenceSession("models/lgbm_fraud.onnx", sess_options=sess_opts)
input_name = ort_session.get_inputs()[0].name

# Dummy single-row input (11 features)
sample = np.random.rand(1, 11).astype(np.float32)

def benchmark(fn, runs=10_000):
    for _ in range(100):  # Warmup
        fn()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)  # ms
    return np.percentile(latencies, [50, 95, 99])

lgb_p50, lgb_p95, lgb_p99 = benchmark(lambda: lgbm_model.predict_proba(sample))
onnx_p50, onnx_p95, onnx_p99 = benchmark(lambda: ort_session.run(None, {input_name: sample}))

speedup = (1 - onnx_p95 / lgb_p95) * 100
print(f"LightGBM -> p50: {lgb_p50:.3f}ms | p95: {lgb_p95:.3f}ms | p99: {lgb_p99:.3f}ms")
print(f"ONNX     -> p50: {onnx_p50:.3f}ms | p95: {onnx_p95:.3f}ms | p99: {onnx_p99:.3f}ms")
print(f"p95 Latency Reduction: {speedup:.1f}%")
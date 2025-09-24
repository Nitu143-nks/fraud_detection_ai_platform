# scripts/bench_latency.py
import time
import numpy as np
import onnxruntime as ort
from pathlib import Path
import json

# Load ONNX model
MODELS_DIR = Path("models")
ONNX = MODELS_DIR / "model.quant.onnx"
if not ONNX.exists():
    ONNX = MODELS_DIR / "model.onnx"

sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])

# Determine expected input features
input_meta = sess.get_inputs()[0]
input_name = input_meta.name
input_shape = input_meta.shape
n_features = input_shape[1] if isinstance(input_shape[1], int) else None

if n_features is None:
    feat_file = MODELS_DIR / "feature_names.json"
    if feat_file.exists():
        n_features = len(json.loads(feat_file.read_text(encoding="utf-8")))
    else:
        n_features = 30  # fallback default

def predict_batch(X: np.ndarray):
    arr = np.array(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return sess.run(None, {input_name: arr})[0]

# --- Benchmark ---
if __name__ == "__main__":
    n = n_features
    X = np.random.randn(1000, n).astype("float32")

    # warmup
    for _ in range(10):
        predict_batch(X[0])

    t0 = time.time()
    for i in range(1000):
        predict_batch(X[i % 1000])
    elapsed = time.time() - t0

    print("Average latency per inference (ms):", (elapsed / 1000) * 1000)

# scripts/onnx_infer.py
import numpy as np
import onnxruntime as ort
from pathlib import Path
import json

MODELS_DIR = Path("models")
ONNX = MODELS_DIR / "model.quant.onnx"
if not ONNX.exists():
    ONNX = MODELS_DIR / "model.onnx"

# Load session
sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])

# Determine expected input shape directly from model
input_meta = sess.get_inputs()[0]
input_name = input_meta.name
input_shape = input_meta.shape  # e.g. [None, 30]
n_features = input_shape[1] if isinstance(input_shape[1], int) else None

print("🔍 ONNX model input:", input_meta)
print("👉 Expected features:", n_features)

# fallback if shape is dynamic or unknown
if n_features is None:
    feat_file = MODELS_DIR / "feature_names.json"
    if feat_file.exists():
        n_features = len(json.loads(feat_file.read_text(encoding="utf-8")))
        print(f"⚠️ Falling back to feature_names.json: {n_features}")
    else:
        n_features = 30
        print("⚠️ Falling back to default: 30 features")

def predict(X):
    arr = np.array(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != n_features:
        raise ValueError(f"Input has {arr.shape[1]} features, but model expects {n_features}")
    out = sess.run(None, {input_name: arr})[0]
    return out

if __name__ == "__main__":
    # Run a test prediction with all zeros
    test_input = np.zeros((1, n_features), dtype=np.float32)
    print("✅ Test pred:", predict(test_input))

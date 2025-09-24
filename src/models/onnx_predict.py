# src/models/onnx_predict.py
from pathlib import Path
import onnxruntime as ort
import numpy as np
import json

MODELS_DIR = Path("models")
ONNX_Q = MODELS_DIR / "model.quant.onnx"
ONNX = MODELS_DIR / "model.onnx"
FEATURES_JSON = MODELS_DIR / "feature_names.json"

_session = None

def _get_session():
    global _session
    if _session is None:
        p = ONNX_Q if ONNX_Q.exists() else ONNX
        if not p.exists():
            raise FileNotFoundError(f"No ONNX model found at {ONNX_Q} or {ONNX}")
        _session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    return _session

def _get_n_features():
    if FEATURES_JSON.exists():
        return len(json.loads(FEATURES_JSON.read_text(encoding="utf-8")))
    # fallback: try to read shapes from session (may be None)
    sess = _get_session()
    inp = sess.get_inputs()[0]
    # dynamic dims will be None -> fallback to 30
    shape = inp.shape
    if len(shape) >= 2 and isinstance(shape[1], int):
        return int(shape[1])
    return 30

def predict_batch(X):
    sess = _get_session()
    arr = np.array(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: arr})[0]
    return out

def predict_single(x):
    out = predict_batch([x])[0]
    # try convert to float
    try:
        return float(out)
    except Exception:
        return out

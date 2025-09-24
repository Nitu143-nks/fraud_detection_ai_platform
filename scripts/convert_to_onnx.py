# scripts/convert_to_onnx.py
from pathlib import Path
import joblib
import json
import sys

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline

from onnxmltools.convert import convert_catboost
from catboost import CatBoostClassifier

MODELS_DIR = Path("models")
OUT_ONNX = MODELS_DIR / "model.onnx"

# -------------------------------
# Load pipeline
# -------------------------------
pipeline = None
if (MODELS_DIR / "full_pipeline.pkl").exists():
    pipeline = joblib.load(MODELS_DIR / "full_pipeline.pkl")
else:
    pre = MODELS_DIR / "preprocessor.pkl"
    mdl = MODELS_DIR / "best_ml_model.pkl"
    if pre.exists() and mdl.exists():
        preproc = joblib.load(pre)
        model = joblib.load(mdl)
        pipeline = Pipeline([("preprocessor", preproc), ("estimator", model)])
    else:
        print("❌ ERROR: no convertible pipeline found (full_pipeline.pkl or preprocessor.pkl + best_ml_model.pkl required)")
        sys.exit(1)

# -------------------------------
# Feature count
# -------------------------------
feat_file = MODELS_DIR / "feature_names.json"
if feat_file.exists():
    try:
        feature_names = json.loads(feat_file.read_text(encoding="utf-8"))
        n_features = len(feature_names)
    except Exception as e:
        print("⚠️ Could not read feature_names.json, defaulting to 30 features:", e)
        n_features = 30
else:
    print("⚠️ WARN: feature_names.json not found — defaulting to 30 features")
    n_features = 30

initial_type = [("float_input", FloatTensorType([None, n_features]))]

# -------------------------------
# Convert to ONNX
# -------------------------------
print(f"Converting pipeline to ONNX (features={n_features})...")

try:
    if isinstance(pipeline, CatBoostClassifier):
        # Direct CatBoost export
        onnx_model = convert_catboost(pipeline, name="CatBoostONNX", initial_types=initial_type)
    elif hasattr(pipeline, "steps") and isinstance(pipeline.steps[-1][1], CatBoostClassifier):
        # If last step is CatBoost inside sklearn Pipeline
        cat_model = pipeline.steps[-1][1]
        onnx_model = convert_catboost(cat_model, name="CatBoostONNX", initial_types=initial_type)
        print("⚠️ NOTE: Only CatBoost model converted (preprocessing not included).")
    else:
        # Pure sklearn pipeline
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type)
except Exception as e:
    print("❌ Conversion failed:", e)
    sys.exit(1)

MODELS_DIR.mkdir(exist_ok=True)
with open(OUT_ONNX, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"✅ Wrote ONNX model to {OUT_ONNX}")

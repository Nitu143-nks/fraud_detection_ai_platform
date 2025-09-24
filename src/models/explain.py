# src/models/explain.py
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from typing import Tuple

from src.config import MODELS_DIR, PROCESSED_DIR

MODEL_PKL = MODELS_DIR / "best_ml_model.pkl"
PREPROCESSOR_PKL = MODELS_DIR / "preprocessor.pkl"
FEATURES_JSON = MODELS_DIR / "feature_names.json"
SHAP_SAMPLE_NPZ = MODELS_DIR / "shap_values_sample.npz"  # optional precomputed


def load_model_and_preprocessor():
    """Load saved model/preprocessor and feature names."""
    model = joblib.load(MODEL_PKL)
    preprocessor = joblib.load(PREPROCESSOR_PKL)
    try:
        with open(FEATURES_JSON, "r") as f:
            feature_names = json.load(f)
    except Exception:
        # fallback: infer from processed CSV
        df = pd.read_csv(PROCESSED_DIR / "processed_creditcard.csv")
        feature_names = [c for c in df.columns if c.lower() != "class"]
    return model, preprocessor, feature_names


def _make_predict_proba_fn(model, preprocessor):
    """
    Return a function fn(X_raw) -> probability_of_positive_class
    Always returns a numpy array, not dict (avoids UI crash).
    """
    def fn(X_raw):
        X = np.array(X_raw)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        X_t = preprocessor.transform(X)
        try:
            probs = model.predict_proba(X_t)
            if probs.ndim == 2 and probs.shape[1] > 1:
                return probs[:, 1]  # fraud probability
            return probs.ravel()
        except Exception:
            pred = model.predict(X_t)
            return np.array(pred).ravel()
    return fn


def build_shap_explainer(background_sample: int = 200, use_precomputed: bool = True):
    """
    Builds and returns (explainer, model, preprocessor, feature_names, precomputed_data).
    If a precomputed shap npz exists, returns None explainer and the loaded precomputed arrays.
    """
    model, preprocessor, feature_names = load_model_and_preprocessor()

    if use_precomputed and SHAP_SAMPLE_NPZ.exists():
        data = np.load(SHAP_SAMPLE_NPZ, allow_pickle=True)
        return None, model, preprocessor, feature_names, data

    df = pd.read_csv(PROCESSED_DIR / "processed_creditcard.csv")
    if "Class" in df.columns:
        df_bg = df.drop(columns=["Class"])
    else:
        df_bg = df.copy()

    n = min(background_sample, len(df_bg))
    X_bg = df_bg.sample(n=n, random_state=42).values

    predict_fn = _make_predict_proba_fn(model, preprocessor)
    explainer = shap.Explainer(predict_fn, X_bg, feature_names=feature_names)

    return explainer, model, preprocessor, feature_names, None

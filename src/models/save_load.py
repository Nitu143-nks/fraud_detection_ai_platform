# src/models/save_load.py
import joblib
import numpy as np
from pathlib import Path

from src.config import MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger("save_load")


def load_artifacts():
    """
    Loads the trained model and optional preprocessor (scaler).
    Returns (scaler, model).
    """
    preproc_path = MODELS_DIR / "preprocessor.pkl"
    model_path = MODELS_DIR / "best_ml_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"❌ Model file not found at {model_path}. Run training first."
        )

    logger.info(f"📂 Loading model from {model_path}")
    model = joblib.load(model_path)

    scaler = None
    if preproc_path.exists():
        logger.info(f"📂 Loading preprocessor from {preproc_path}")
        scaler = joblib.load(preproc_path)
    else:
        logger.warning("⚠️ Preprocessor not found, proceeding without scaling.")

    return scaler, model


def predict_single(features):
    """
    Predict fraud probability for a single input.

    Args:
        features (list | np.ndarray): Numeric features (ordered as during training).

    Returns:
        dict: { "probability": float, "prediction": int }
    """
    scaler, model = load_artifacts()

    x = np.array(features).reshape(1, -1)
    if scaler is not None:
        x = scaler.transform(x)

    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(x)[0, 1])
    else:
        prob = float(model.predict(x)[0])

    pred = int(prob >= 0.5)

    logger.info(f"🔮 Prediction: {pred} (prob={prob:.4f})")
    return {"probability": prob, "prediction": pred}


def predict_batch(X):
    """
    Predict fraud probabilities for multiple samples.

    Args:
        X (np.ndarray | list of lists): 2D numeric array.

    Returns:
        dict: { "probabilities": np.ndarray, "predictions": np.ndarray }
    """
    scaler, model = load_artifacts()

    X = np.array(X)
    if scaler is not None:
        X = scaler.transform(X)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = model.predict(X).astype(float)

    preds = (probs >= 0.5).astype(int)

    logger.info(f"🔮 Batch predictions done for {len(X)} samples")
    return {"probabilities": probs, "predictions": preds}



if __name__ == "__main__":
    logger.info("🚀 Running save_load.py as script...")
    scaler, model = load_artifacts()
    logger.info(f"✅ Model type: {type(model).__name__}")
    if scaler:
        logger.info("✅ Preprocessor loaded.")
    else:
        logger.info("⚠️ No preprocessor found.")

# src/pipelines/ml_pipeline.py
import os
import joblib
import numpy as np
import shap

from src.features.feature_engineering import build_and_save_processed
from src.models.train import main as train_main
from src.config import MODELS_DIR
from src.utils.logger import get_logger
from src.data_ingestion.load_data import load_processed_df

logger = get_logger("ml_pipeline")


def run_all(label_col: str | None = None, compute_shap: bool = True) -> None:
    """
    Full ML pipeline:
    1. Preprocess dataset
    2. Train models
    3. Optionally compute SHAP values for feature importance
    """
    # 1) Preprocess
    info = build_and_save_processed(label_col=label_col)
    logger.info(f"✅ Preprocessing done → {info}")

    # 2) Train models
    logger.info("🚀 Starting training...")
    train_main()
    logger.info("✅ Training finished.")

    # 3) Optional SHAP analysis
    if not compute_shap:
        logger.info("⚠️ Skipping SHAP computation.")
        return

    try:
        logger.info("🔎 Computing SHAP (sampled) ...")

        # Load best model
        model_path = MODELS_DIR / "best_ml_model.pkl"
        if not model_path.exists():
            logger.warning("❌ No trained model found at %s", model_path)
            return

        model = joblib.load(model_path)

        # Load processed dataset
        df = load_processed_df()
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        # Extract feature matrix
        X = df[numeric_cols].values
        sample_size = min(1000, X.shape[0])
        idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X_sample = X[idx]

        # Choose SHAP explainer
        if hasattr(model, "get_booster"):  # XGBoost
            explainer = shap.TreeExplainer(model.get_booster(), data=X_sample)
            shap_values = explainer.shap_values(X_sample)
        elif hasattr(model, "predict_proba"):
            explainer = shap.Explainer(model.predict_proba, X_sample)
            shap_values = explainer(X_sample).values
        else:
            logger.warning("Model does not support SHAP explanation.")
            return

        # Save SHAP values
        shap_file = MODELS_DIR / "shap_values_sample.npz"
        np.savez_compressed(
            shap_file,
            shap_values=shap_values,
            feature_names=np.array(numeric_cols),
            sample_idx=idx,
        )
        logger.info(f"✅ Saved SHAP sample at {shap_file}")

    except Exception as e:
        logger.exception("❌ SHAP computation failed (continuing): %s", e)


if __name__ == "__main__":
    logger.info("🚀 Running ML pipeline as script...")
    run_all()
    logger.info("✅ ML pipeline completed.")

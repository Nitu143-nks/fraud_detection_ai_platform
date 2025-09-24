
# src/models/train.py
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.data_ingestion.load_data import load_numpy_splits
from src.config import MODELS_DIR
from src.utils.logger import get_logger

logger = get_logger("train")


def evaluate_and_get_probs(model, X_test, y_test):
    """
    Returns prediction probabilities and ROC-AUC for a trained model.
    Falls back to hard predictions if predict_proba is unavailable.
    """
    try:
        probs = model.predict_proba(X_test)[:, 1]
    except Exception:
        probs = model.predict(X_test).astype(float)

    auc = roc_auc_score(y_test, probs)
    return probs, auc


def main():
    logger.info("🚀 Starting model training...")

    # Load preprocessed arrays
    X_train, X_test, y_train, y_test = load_numpy_splits()
    logger.info(f"✅ Loaded arrays: X_train {X_train.shape}, X_test {X_test.shape}")

    # Candidate models
    models = {
        "logreg": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        ),
        "rf": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        ),
        "xgb": XGBClassifier(
            n_estimators=200,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42
        ),
        "cat": CatBoostClassifier(
            iterations=300,
            depth=6,
            verbose=0,
            random_state=42
        )
    }

    best_auc = -1.0
    best_name, best_model, best_probs = None, None, None

    # Train & evaluate
    for name, model in models.items():
        logger.info(f"🔄 Training {name} ...")
        model.fit(X_train, y_train)

        probs, auc = evaluate_and_get_probs(model, X_test, y_test)
        logger.info(f"📊 {name} ROC-AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc, best_model, best_name, best_probs = auc, model, name, probs

    # Save best model
    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    model_path = MODELS_DIR / "best_ml_model.pkl"
    joblib.dump(best_model, model_path)
    logger.info(f"🏆 Best model: {best_name} with AUC {best_auc:.4f}")
    logger.info(f"💾 Saved best model → {model_path}")

    # Save probabilities for analysis
    np.save(MODELS_DIR / "best_model_probs.npy", best_probs)
    logger.info("💾 Saved best_model_probs.npy")

    # Generate classification report
    preds = (best_probs >= 0.5).astype(int)
    report = classification_report(y_test, preds)

    # Save report
    report_path = MODELS_DIR / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    logger.info(f"📑 Classification report saved at {report_path}")
    logger.info("\n" + report)


if __name__ == "__main__":
    main()

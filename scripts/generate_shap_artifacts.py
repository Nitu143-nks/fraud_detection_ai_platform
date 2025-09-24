"""
Generate SHAP artifacts for fraud detection models.
Handles feature importance and explanation visualizations.
"""

import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from src.config import PROCESSED_DIR, MODELS_DIR, ARTIFACTS_DIR

# Paths
csv_path = PROCESSED_DIR / "processed_creditcard.csv"
model_path = MODELS_DIR / "best_ml_model.pkl"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    # 1. Load processed data
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Class"])
    y = df["Class"]
    feature_names = X.columns.tolist()

    # 2. Load trained model (with scaler inside pipeline if applicable)
    model = joblib.load(model_path)

    # ⚡ Ensure consistent input format for sklearn (no warning)
    # Use numpy array for model, keep feature_names separately for SHAP
    X_np = X.values  

    # 3. Init SHAP explainer
    explainer = shap.Explainer(model, X_np, feature_names=feature_names)

    # 4. Compute SHAP values (use a sample for speed)
    X_sample = X_np[:500]  # smaller sample for demo
    shap_values = explainer(X_sample)

    # 5. Save summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_summary.png", dpi=150)
    plt.close()

    # 6. Save bar plot
    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_bar.png", dpi=150)
    plt.close()

    print(f"✅ SHAP artifacts saved in {ARTIFACTS_DIR}")

if __name__ == "__main__":
    main()

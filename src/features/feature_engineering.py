# src/features/feature_engineering.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

from src.config import PROCESSED_DIR, MODELS_DIR
from src.data_ingestion.load_data import load_raw_df
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Possible fraud label names
LABEL_CANDIDATES = ["class", "is_fraud", "fraud", "label", "target"]

def build_and_save_processed(label_col: str = None):
    """
    Load raw dataset, preprocess it (scaling, split), and save processed artifacts.
    
    Args:
        label_col (str, optional): Name of fraud label column. If None, will auto-detect.

    Returns:
        dict: Paths of saved processed files and arrays.
    """
    df = load_raw_df()
    logger.info(f"Raw dataset loaded with shape {df.shape}")

    # --- Auto-detect label col if not provided ---
    if label_col is None:
        for c in df.columns:
            if c.lower() in LABEL_CANDIDATES:
                label_col = c
                break
    if label_col is None:
        raise ValueError("❌ Label column not found. Provide label_col argument.")

    logger.info(f"Using label column: {label_col}")

    # --- Select numeric cols + label ---
    numeric = df.select_dtypes(include=["number"]).copy()
    if label_col not in numeric.columns:
        numeric[label_col] = df[label_col].values

    # clean dataset
    numeric = numeric.drop_duplicates().reset_index(drop=True)
    numeric = numeric.dropna(subset=[label_col])

    # Save processed CSV
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_csv = PROCESSED_DIR / "processed_creditcard.csv"
    numeric.to_csv(processed_csv, index=False)
    logger.info(f"Processed dataset saved at {processed_csv} with shape {numeric.shape}")

    # --- Train/Test Split ---
    X = numeric.drop(columns=[label_col]).values
    y = numeric[label_col].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # --- Scaling ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save arrays & preprocessor
    np.save(PROCESSED_DIR / "X_train.npy", X_train_scaled)
    np.save(PROCESSED_DIR / "X_test.npy", X_test_scaled)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    joblib.dump(scaler, MODELS_DIR / "preprocessor.pkl")

    logger.info("✅ Numpy arrays + preprocessor saved")

    return dict(
        processed_csv=str(processed_csv),
        arrays_dir=str(PROCESSED_DIR),
        scaler=str(MODELS_DIR / "preprocessor.pkl"),
    )


if __name__ == "__main__":
    logger.info("🚀 Running feature_engineering.py as script...")
    result = build_and_save_processed()
    print("Artifacts saved:", result)

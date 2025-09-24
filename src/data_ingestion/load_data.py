# src/data_ingestion/load_data.py
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from src.config import RAW_DIR, PROCESSED_DIR


def find_raw_file() -> Path:
    """
    Look for a raw dataset file in RAW_DIR (CSV preferred).
    Raises an error if nothing is found.
    """
    files = list(RAW_DIR.glob("*.csv")) + list(RAW_DIR.glob("*.xlsx")) + list(RAW_DIR.glob("*.xls"))
    if not files:
        raise FileNotFoundError(
            f"No raw dataset found in {RAW_DIR}. "
            "Please place your dataset (e.g., creditcard.csv) there."
        )

    # prefer CSV if available
    for f in files:
        if f.suffix.lower() == ".csv":
            return f
    return files[0]


def load_raw_df() -> pd.DataFrame:
    """
    Load the raw dataset (CSV or Excel).
    """
    f = find_raw_file()
    if f.suffix.lower() == ".csv":
        return pd.read_csv(f)
    return pd.read_excel(f)


def load_processed_df() -> pd.DataFrame:
    """
    Load the processed dataset (expects processed_creditcard.csv).
    """
    processed = PROCESSED_DIR / "processed_creditcard.csv"
    if not processed.exists():
        raise FileNotFoundError(
            f"No processed dataset found at {processed}. "
            "Run preprocessing first to generate it."
        )
    return pd.read_csv(processed)


def load_numpy_splits() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load numpy train/test splits from PROCESSED_DIR.
    Expects X_train.npy, X_test.npy, y_train.npy, y_test.npy
    """
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    print("✅ Running load_data.py test...")

    try:
        raw_df = load_raw_df()
        print(f"Raw dataset loaded with shape: {raw_df.shape}")
    except Exception as e:
        print("⚠️ Raw data not loaded:", e)

    try:
        processed_df = load_processed_df()
        print(f"Processed dataset loaded with shape: {processed_df.shape}")
    except Exception as e:
        print("⚠️ Processed data not loaded:", e)

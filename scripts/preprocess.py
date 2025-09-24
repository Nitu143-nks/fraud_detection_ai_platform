import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

# Paths
RAW_DATA_PATH = "../data/raw/creditcard.csv"   # Corrected to .csv
PROCESSED_DATA_PATH = "../data/processed/processed_creditcard.csv"

def load_data():
    print("🔹 Loading dataset...")
    df = pd.read_csv(RAW_DATA_PATH)   # Read CSV instead of Excel
    print(f"✅ Loaded dataset with shape: {df.shape}")
    return df

def preprocess_data(df):
    print("🔹 Preprocessing dataset...")

    # Ensure Amount and Time columns exist
    if "Amount" in df.columns and "Time" in df.columns:
        scaler = StandardScaler()
        df[["scaled_amount", "scaled_time"]] = scaler.fit_transform(df[["Amount", "Time"]])

        # Drop old columns
        df = df.drop(["Amount", "Time"], axis=1)
    else:
        print("⚠️ 'Amount' or 'Time' columns not found, skipping scaling.")

    print("✅ Preprocessing complete.")
    return df

def save_data(df):
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"📂 Processed dataset saved at: {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    df = load_data()
    df = preprocess_data(df)
    save_data(df)

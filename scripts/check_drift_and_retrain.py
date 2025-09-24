# scripts/check_drift_and_retrain.py
import json, subprocess
from pathlib import Path
import pandas as pd

MODELS_DIR = Path("models")
PROCESSED_DIR = Path("data") / "processed"
BASELINE = MODELS_DIR / "baseline_stats.json"

df = pd.read_csv(PROCESSED_DIR / "processed_creditcard.csv")
numeric_cols = [c for c in df.select_dtypes("number").columns if c not in ("Class","Time")]

current = df[numeric_cols].mean().to_dict()
if BASELINE.exists():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
else:
    baseline = {c: {"mean": current[c]} for c in numeric_cols}
drift_cols = []
for c in numeric_cols:
    base_mean = baseline.get(c, {}).get("mean", 0.0)
    if base_mean == 0:
        if abs(current[c]) > 0.1:
            drift_cols.append(c)
    else:
        if abs(current[c] - base_mean) / max(abs(base_mean), 1e-8) > 0.10:
            drift_cols.append(c)

if drift_cols:
    print("Drift detected on:", drift_cols)
    # retrain (runs your training routine)
    subprocess.run(["python", "-m", "src.models.train"], check=True)
    # update baseline
    MODELS_DIR.mkdir(exist_ok=True)
    new_baseline = {c: {"mean": float(current[c])} for c in numeric_cols}
    BASELINE.write_text(json.dumps(new_baseline))
else:
    print("No significant drift detected.")

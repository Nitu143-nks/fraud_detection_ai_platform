# scripts/create_demo_model.py
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True, parents=True)

# tiny synthetic training data
rng = np.random.RandomState(42)
X = rng.normal(size=(200, 30)).astype(float)
y = (rng.rand(200) > 0.95).astype(int)  # sparse frauds

clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X, y)

# save model
model_path = MODELS_DIR / "demo_model.pkl"
joblib.dump(clf, model_path)
print("Wrote demo model:", model_path)

# write feature names (30)
feat_file = MODELS_DIR / "feature_names.json"
feature_names = [f"V{i}" for i in range(1, 31)]
feat_file.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
print("Wrote feature names:", feat_file)

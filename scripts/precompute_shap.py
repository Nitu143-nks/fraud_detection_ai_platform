# scripts/precompute_shap.py
import sys, os
from pathlib import Path

# Ensure project root is on sys.path so "import src..." works even if user forgets PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent  # project root
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# now safe imports
import numpy as np
import pandas as pd
from src.models.explain import load_model_and_preprocessor, _make_predict_proba_fn  # ensure explain.py exists
import shap
from src.config import PROCESSED_DIR, MODELS_DIR


def main():
    print("Project root:", ROOT_DIR)
    model, preprocessor, feature_names = load_model

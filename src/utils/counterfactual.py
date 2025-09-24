# src/utils/counterfactual.py
from typing import List
from src.models.onnx_predict import predict_single

def counterfactual_amount(feature_names: List[str], base_vec: List[float],
                          steps=[-50, -20, -10, 10, 20, 50], amount_col="Amount"):
    if amount_col not in feature_names:
        raise ValueError(f"{amount_col} not in feature_names")
    i = feature_names.index(amount_col)
    results = []
    for d in steps:
        v = list(base_vec)
        v[i] = max(0.0, float(v[i]) + d)
        p = predict_single(v)
        results.append({"delta": d, "amount": v[i], "prob": float(p)})
    return results

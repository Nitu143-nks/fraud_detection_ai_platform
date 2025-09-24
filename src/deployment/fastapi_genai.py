"""
FastAPI app exposing Fraud Detection + RAG endpoints.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.models.save_load import predict_single
from src.genai.rag_query import synthesize_local
from src.utils.logger import get_logger

logger = get_logger("api")
app = FastAPI(title="Fraud Detection API (Local RAG Demo)")


class PredictPayload(BaseModel):
    features: list


@app.post("/predict")
def predict(payload: PredictPayload):
    """Predict fraud label from structured features."""
    try:
        out = predict_single(payload.features)
        return {"ok": True, "result": out}
    except Exception as e:
        logger.exception("Predict failed")
        raise HTTPException(status_code=500, detail=str(e))


class AskPayload(BaseModel):
    q: str
    k: int = 4


@app.post("/ask")
def ask(payload: AskPayload):
    """Ask natural language questions about fraud patterns."""
    try:
        res = synthesize_local(payload.q, k=payload.k)
        return {"ok": True, "result": res}
    except Exception as e:
        logger.exception("RAG failed")
        raise HTTPException(status_code=500, detail=str(e))


# src/deployment/fastapi_genai.py  (minimal additions)
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import os, numpy as np
from typing import List

app = FastAPI(title="Fraud API (ONNX)")

# API key optional (set env var API_KEY)
API_KEY = os.getenv("API_KEY", "")

class BatchRequest(BaseModel):
    features: List[List[float]]  # list of vectors for batch

class SingleRequest(BaseModel):
    features: List[float]

# try to use ONNX predictor if available
try:
    from src.models.onnx_predict import predict_batch, predict_single, _get_session
    # warmup at startup
    @app.on_event("startup")
    def _startup():
        try:
            _get_session()
        except Exception as e:
            print("ONNX session error:", e)
except Exception:
    predict_batch = None
    predict_single = None

def _check_api_key(req: Request):
    if API_KEY:
        if req.headers.get("x-api-key") != API_KEY:
            raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/predict_batch")
def predict_batch_endpoint(req: BatchRequest, request: Request):
    _check_api_key(request)
    if predict_batch is None:
        raise HTTPException(status_code=503, detail="ONNX predictor not available")
    try:
        preds = predict_batch(req.features).tolist()
        return {"preds": preds}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
def predict_single_endpoint(req: SingleRequest, request: Request):
    _check_api_key(request)
    if predict_single is None:
        raise HTTPException(status_code=503, detail="ONNX predictor not available")
    try:
        p = predict_single(req.features)
        return {"pred": float(p)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status":"ok"}

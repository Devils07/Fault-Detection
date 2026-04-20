"""
FastAPI inference server for TEP fault detection.

Run locally:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Environment variables:
    MODEL_CHECKPOINT  — path to best.pt (required)
    SCALER_PATH       — path to scaler.pkl (defaults to sibling of checkpoint)

Endpoints:
    GET  /                — landing page (links)
    GET  /health          — health check
    GET  /model/info      — architecture, params, class mapping, input shape
    POST /predict         — single window prediction
    POST /predict/batch   — batch of windows
    GET  /ui              — simple browser UI for interactive demos
"""
from __future__ import annotations

import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data import fault_name, TEPWindowDataset
from src.models import build_model, count_parameters


# ---------------------------------------------------------------------------
# Global state, populated during lifespan startup
# ---------------------------------------------------------------------------
class ModelState:
    model: Optional[torch.nn.Module] = None
    scaler = None
    device: Optional[torch.device] = None
    config: Optional[dict] = None
    class_to_fault: Optional[dict] = None
    sensor_cols: Optional[list] = None
    window_size: Optional[int] = None
    n_features: Optional[int] = None


state = ModelState()


# ---------------------------------------------------------------------------
def load_model() -> None:
    """Load the model, scaler, and metadata into `state`. Called at startup."""
    ckpt_path = os.environ.get("MODEL_CHECKPOINT")
    if not ckpt_path:
        raise RuntimeError("MODEL_CHECKPOINT environment variable must be set")

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise RuntimeError(f"Checkpoint not found at {ckpt_path}")

    scaler_path = Path(os.environ.get("SCALER_PATH", ckpt_path.parent / "scaler.pkl"))
    if not scaler_path.exists():
        raise RuntimeError(f"Scaler not found at {scaler_path}")

    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=state.device, weights_only=False)
    cfg = ckpt["config"]

    model = build_model(
        cfg["model"]["type"],
        n_features=cfg["preprocessing"]["n_features"],
        n_classes=ckpt["n_classes"],
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(state.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with open(scaler_path, "rb") as f:
        state.scaler = pickle.load(f)

    state.model = model
    state.config = cfg
    state.class_to_fault = ckpt["class_to_fault"]
    state.sensor_cols = ckpt["sensor_cols"]
    state.window_size = cfg["preprocessing"]["window_size"]
    state.n_features = cfg["preprocessing"]["n_features"]
    print(f"Loaded {cfg['model']['type']} model on {state.device} "
          f"({count_parameters(model):,} params)")


# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="TEP Fault Detection API",
    description="Deep-learning inference server for Tennessee Eastman Process fault detection",
    version="1.0.0",
    lifespan=lifespan,
)


# Mount static UI if it exists
static_dir = Path(__file__).resolve().parents[2] / "static"
if static_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(static_dir), html=True), name="ui")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """A single window: 2D list with shape (window_size, 52)."""
    window: List[List[float]] = Field(
        ...,
        description="Sensor readings shaped (window_size, 52). Column order must "
                    "match /model/info -> sensor_cols (xmeas_1..41 then xmv_1..11).",
    )


class BatchPredictRequest(BaseModel):
    """Multiple windows: 3D list with shape (batch, window_size, 52)."""
    windows: List[List[List[float]]]


class Prediction(BaseModel):
    predicted_fault: int
    predicted_fault_name: str
    confidence: float
    is_fault: bool
    top3: list[dict]


class BatchPredictResponse(BaseModel):
    predictions: List[Prediction]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _validate_shape(arr: np.ndarray, expected_rank: int) -> None:
    """Shared validation for single and batch endpoints."""
    if arr.ndim != expected_rank:
        raise HTTPException(400, f"Expected {expected_rank}-D array, got {arr.ndim}-D")
    window_size = state.window_size
    n_features = state.n_features
    if expected_rank == 2:
        if arr.shape != (window_size, n_features):
            raise HTTPException(400,
                f"Expected shape ({window_size}, {n_features}), got {arr.shape}")
    else:  # 3
        if arr.shape[1:] != (window_size, n_features):
            raise HTTPException(400,
                f"Expected shape (batch, {window_size}, {n_features}), got {arr.shape}")


def _predict(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run forward pass. x has shape (B, T, F). Returns (preds, probs)."""
    # Scale each window using the training-set scaler (fit on flat 2D sensor data)
    B, T, F = x.shape
    x_scaled = state.scaler.transform(x.reshape(-1, F)).reshape(B, T, F).astype(np.float32)

    with torch.no_grad():
        tensor = torch.from_numpy(x_scaled).to(state.device)
        logits = state.model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    return preds, probs


def _build_prediction(pred_class: int, probs: np.ndarray) -> Prediction:
    pred_fault = state.class_to_fault[int(pred_class)]
    top3_idx = probs.argsort()[-3:][::-1]
    top3 = [
        {
            "fault": state.class_to_fault[int(i)],
            "fault_name": fault_name(state.class_to_fault[int(i)]),
            "probability": float(probs[i]),
        }
        for i in top3_idx
    ]
    return Prediction(
        predicted_fault=pred_fault,
        predicted_fault_name=fault_name(pred_fault),
        confidence=float(probs[pred_class]),
        is_fault=pred_fault != 0,
        top3=top3,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html><body style="font-family:system-ui;max-width:640px;margin:4rem auto;padding:0 1rem">
        <h1>TEP Fault Detection API</h1>
        <p>Real-time inference for Tennessee Eastman Process sensor data.</p>
        <ul>
            <li><a href="/docs">Swagger UI</a> &mdash; interactive API docs</li>
            <li><a href="/model/info">/model/info</a> &mdash; architecture & class map</li>
            <li><a href="/ui/">/ui</a> &mdash; browser demo</li>
            <li><a href="/health">/health</a> &mdash; health check</li>
        </ul>
    </body></html>
    """


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": state.model is not None}


@app.get("/model/info")
def model_info():
    if state.model is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "model_type": state.config["model"]["type"],
        "n_parameters": count_parameters(state.model),
        "device": str(state.device),
        "window_size": state.window_size,
        "n_features": state.n_features,
        "n_classes": len(state.class_to_fault),
        "sensor_cols": state.sensor_cols,
        "class_to_fault": {int(k): int(v) for k, v in state.class_to_fault.items()},
        "fault_descriptions": {
            int(v): fault_name(int(v)) for v in state.class_to_fault.values()
        },
    }


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest):
    if state.model is None:
        raise HTTPException(503, "Model not loaded")
    arr = np.asarray(request.window, dtype=np.float32)
    _validate_shape(arr, expected_rank=2)
    preds, probs = _predict(arr[None, ...])  # add batch dim
    return _build_prediction(int(preds[0]), probs[0])


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest):
    if state.model is None:
        raise HTTPException(503, "Model not loaded")
    arr = np.asarray(request.windows, dtype=np.float32)
    _validate_shape(arr, expected_rank=3)
    preds, probs = _predict(arr)
    return BatchPredictResponse(
        predictions=[_build_prediction(int(p), probs[i]) for i, p in enumerate(preds)]
    )
# ---------------------------------------------------------------------------
# Sample-from-real-data endpoint (for the demo UI)
# ---------------------------------------------------------------------------
from pathlib import Path
import random

# Lazy-loaded test dataset — only loaded the first time /sample is hit
_test_dataset_cache = {"ds": None}


def _get_test_dataset():
    if _test_dataset_cache["ds"] is not None:
        return _test_dataset_cache["ds"]

    cfg = state.config
    processed = Path(cfg["data"]["processed_dir"])
    test_paths = [
        processed / "TEP_FaultFree_Testing.parquet",
        processed / "TEP_Faulty_Testing.parquet",
    ]
    for p in test_paths:
        if not p.exists():
            raise HTTPException(503, f"Test data not found at {p}")

    ds = TEPWindowDataset(
        parquet_paths=test_paths,
        window_size=cfg["preprocessing"]["window_size"],
        stride=cfg["preprocessing"]["stride"],
        split="test",
        scaler=state.scaler,
        included_faults=cfg["preprocessing"].get("included_faults"),
        max_samples_per_class=500,       # keep memory reasonable
        seed=42,
    )
    # Build a fault-number -> list of indices map for fast sampling
    by_fault: dict[int, list[int]] = {}
    for i, w in enumerate(ds.windows):
        by_fault.setdefault(w.label, []).append(i)

    _test_dataset_cache["ds"] = ds
    _test_dataset_cache["by_fault"] = by_fault
    return ds


@app.get("/sample")
def get_sample(fault: Optional[int] = None):
    """Return a random real test window, optionally filtered to a specific fault.

    Query params:
        fault: Optional fault number (0 = Normal, 1-20 = specific fault).
               If omitted, picks any fault at random.
    """
    ds = _get_test_dataset()
    by_fault = _test_dataset_cache["by_fault"]

    if fault is None:
        fault = random.choice(list(by_fault.keys()))
    elif fault not in by_fault:
        raise HTTPException(404, f"No test windows available for fault {fault}")

    # Pick a random window from that fault
    idx = random.choice(by_fault[fault])
    x, y = ds[idx]

    # x is scaled (standardized). For display, we want to un-scale so the user
    # sees realistic sensor values, but we'll keep the scaled version for
    # inference. Send both.
    x_scaled = x.numpy()
    x_raw = state.scaler.inverse_transform(x_scaled)

    return {
        "true_fault": int(fault),
        "true_fault_name": fault_name(int(fault)),
        "window_raw": x_raw.tolist(),           # un-scaled, for display
        "window_scaled": x_scaled.tolist(),     # scaled, for inference
    }
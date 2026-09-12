from pathlib import Path
import json

from fastapi import FastAPI
from pydantic import BaseModel
from xgboost import XGBClassifier


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parents[3]

MODEL_FILE = (
    PROJECT_FOLDER
    / "models"
    / "xgboost_pairs_model.json"
)

METADATA_FILE = PROJECT_FOLDER / "pairs_model_metadata.json"


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

if METADATA_FILE.exists() and METADATA_FILE.stat().st_size > 0:
    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )
else:
    metadata = {
        "model_name": "XGBoost Pairs Trading Model",
        "confidence_threshold": 0.60,
        "features": [
            "z_score",
            "absolute_z_score",
            "z_score_change_1d",
            "spread_volatility",
            "spread_change_1d",
            "asset_a_return_1d",
            "asset_b_return_1d",
            "asset_a_return_5d",
            "asset_b_return_5d",
            "pair_return_5d",
            "position",
        ],
        "training_start_date": "N/A",
        "training_end_date": "N/A",
    }


FEATURES = metadata["features"]

CONFIDENCE_THRESHOLD = metadata["confidence_threshold"]


# --------------------------------------------------
# Load ML model
# --------------------------------------------------

model = None

if MODEL_FILE.exists():
    try:
        model = XGBClassifier()
        model.load_model(MODEL_FILE)
    except Exception:
        model = None


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="QuantForge ML API",
    description="ML-powered pairs-trading research API",
    version="0.1.0",
)


# --------------------------------------------------
# Request model
# --------------------------------------------------

class TradeFeatures(BaseModel):
    z_score: float
    absolute_z_score: float
    z_score_change_1d: float
    spread_volatility: float
    spread_change_1d: float
    asset_a_return_1d: float
    asset_b_return_1d: float
    asset_a_return_5d: float
    asset_b_return_5d: float
    pair_return_5d: float
    position: float


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to QuantForge ML API",
        "status": "running",
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


# --------------------------------------------------
# Model information
# --------------------------------------------------

@app.get("/model-info")
def model_info():
    return {
        "model_name": metadata["model_name"],
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "features": FEATURES,
        "training_period": {
            "start": metadata["training_start_date"],
            "end": metadata["training_end_date"],
        },
        "model_loaded": model is not None,
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(features: TradeFeatures):

    if model is None:
        return {
            "status": "error",
            "message": "ML model file is not available yet.",
            "model_file": str(MODEL_FILE),
        }

    values = [[
        features.z_score,
        features.absolute_z_score,
        features.z_score_change_1d,
        features.spread_volatility,
        features.spread_change_1d,
        features.asset_a_return_1d,
        features.asset_b_return_1d,
        features.asset_a_return_5d,
        features.asset_b_return_5d,
        features.pair_return_5d,
        features.position,
    ]]

    prediction = model.predict(values)[0]

    probabilities = model.predict_proba(values)[0]

    confidence = float(max(probabilities))

    return {
        "prediction": int(prediction),
        "confidence": confidence,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "trade_signal": (
            "TRADE"
            if confidence >= CONFIDENCE_THRESHOLD
            else "NO_TRADE"
        ),
    }
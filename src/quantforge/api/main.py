from pathlib import Path
import json
import math
import os

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from xgboost import XGBClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parents[3]

MODEL_FILE = (
    PROJECT_FOLDER
    / "models"
    / "xgboost_pairs_model.json"
)

METADATA_FILE = (
    PROJECT_FOLDER
    / "models"
    / "xgboost_pairs_model_metadata.json"
)


# ============================================================
# DEFAULT METADATA
# ============================================================

DEFAULT_METADATA = {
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
        "position"
    ],

    "training_start_date": "N/A",
    "training_end_date": "N/A"
}


# ============================================================
# LOAD METADATA
# ============================================================

metadata = DEFAULT_METADATA.copy()

if METADATA_FILE.exists() and METADATA_FILE.stat().st_size > 0:

    try:

        loaded_metadata = json.loads(
            METADATA_FILE.read_text(encoding="utf-8")
        )

        metadata.update(loaded_metadata)

        print("Metadata loaded successfully.")

    except (json.JSONDecodeError, OSError) as error:

        print(
            f"Warning: Could not read metadata file: {error}"
        )


FEATURES = metadata["features"]

CONFIDENCE_THRESHOLD = float(
    metadata["confidence_threshold"]
)


# ============================================================
# LOAD XGBOOST MODEL
# ============================================================

model = None

if MODEL_FILE.exists():

    try:

        model = XGBClassifier()

        model.load_model(MODEL_FILE)

        print(
            f"Model loaded successfully: {MODEL_FILE}"
        )

    except Exception as error:

        print(
            f"Warning: Could not load XGBoost model: {error}"
        )

        model = None

else:

    print(
        f"Warning: Model file not found: {MODEL_FILE}"
    )


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(
    title="QuantForge ML API",
    description="ML-powered pairs-trading research API",
    version="0.2.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        origin.strip().rstrip("/")
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ],

    allow_credentials=False,

    allow_methods=["*"],

    allow_headers=["*"]
)


# ============================================================
# INPUT DATA MODEL
# ============================================================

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


# ============================================================
# BACKTEST INPUT MODEL
# ============================================================

class BacktestRequest(BaseModel):

    asset_a_returns: list[float]

    asset_b_returns: list[float]

    signals: list[float]

    fee_bps: float = 5.0

    slippage_bps: float = 0.0

    half_spread_bps: float = 0.0


class PairBacktestRequest(BacktestRequest):

    pair: str


class MultiPairBacktestRequest(BaseModel):

    pairs: list[PairBacktestRequest]


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to QuantForge ML API",
        "status": "running"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/model-info")
def model_info():

    return {

        "model_name": metadata["model_name"],

        "confidence_threshold":
            CONFIDENCE_THRESHOLD,

        "features":
            FEATURES,

        "training_period": {

            "start":
                metadata["training_start_date"],

            "end":
                metadata["training_end_date"]
        },

        "model_loaded":
            model is not None,

        "model_file":
            str(MODEL_FILE),

        "metadata_file":
            str(METADATA_FILE)
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict(features: TradeFeatures):

    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if model is None:

        return {

            "status": "error",

            "message":
                "XGBoost model is not loaded.",

            "model_file":
                str(MODEL_FILE)
        }


    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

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

        features.position
    ]]


    # --------------------------------------------------------
    # Check input values
    # --------------------------------------------------------

    if not all(
        math.isfinite(float(x))
        for x in values[0]
    ):

        return {

            "status": "error",

            "message":
                "Input contains NaN or infinite values."
        }


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    try:

        prediction = model.predict(values)[0]

        probabilities = model.predict_proba(values)[0]

    except Exception as error:

        return {

            "status": "error",

            "message":
                f"Model prediction failed: {error}"
        }


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = float(
        max(probabilities)
    )


    # --------------------------------------------------------
    # Check confidence
    # --------------------------------------------------------

    if not math.isfinite(confidence):

        return {

            "status": "error",

            "message":
                "Model returned an invalid confidence value."
        }


    # --------------------------------------------------------
    # Trading decision
    # --------------------------------------------------------

    if confidence >= CONFIDENCE_THRESHOLD:

        trade_signal = "TRADE"

    else:

        trade_signal = "NO_TRADE"


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "status":
            "success",

        "prediction":
            int(prediction),

        "confidence":
            confidence,

        "confidence_threshold":
            CONFIDENCE_THRESHOLD,

        "trade_signal":
            trade_signal
    }


# ============================================================
# BACKTEST
# ============================================================

@app.post("/backtest")
def backtest(request: BacktestRequest):

    # --------------------------------------------------------
    # Validate lengths
    # --------------------------------------------------------

    if len(request.asset_a_returns) == 0:

        return {

            "status": "error",

            "message":
                "Backtest data cannot be empty."
        }


    if len(request.asset_a_returns) != len(
        request.asset_b_returns
    ):

        return {

            "status": "error",

            "message":
                "Asset A and Asset B returns must have the same length."
        }


    if len(request.asset_a_returns) != len(
        request.signals
    ):

        return {

            "status": "error",

            "message":
                "Returns and signals must have the same length."
        }


    # --------------------------------------------------------
    # Convert to numpy arrays
    # --------------------------------------------------------

    asset_a = np.asarray(
        request.asset_a_returns,
        dtype=float
    )

    asset_b = np.asarray(
        request.asset_b_returns,
        dtype=float
    )

    signals = np.asarray(
        request.signals,
        dtype=float
    )


    # --------------------------------------------------------
    # Validate numbers
    # --------------------------------------------------------

    if not (
        np.isfinite(asset_a).all()
        and
        np.isfinite(asset_b).all()
        and
        np.isfinite(signals).all()
    ):

        return {

            "status": "error",

            "message":
                "Backtest data contains NaN or infinite values."
        }


    # --------------------------------------------------------
    # Dollar-neutral pair return
    #
    # Long A / Short B:
    #
    #     0.5 * (A return - B return)
    #
    # Short A / Long B:
    #
    #     -0.5 * (A return - B return)
    # --------------------------------------------------------

    pair_returns = (
        0.5
        * signals
        * (asset_a - asset_b)
    )


    # --------------------------------------------------------
    # Trading costs
    # --------------------------------------------------------

    total_cost_bps = (
        request.fee_bps
        +
        request.slippage_bps
        +
        request.half_spread_bps
    )


    cost_rate = total_cost_bps / 10000.0


    # --------------------------------------------------------
    # Turnover
    # --------------------------------------------------------

    previous_position = np.concatenate(
        ([0.0], signals[:-1])
    )

    turnover = np.abs(
        signals - previous_position
    )


    # --------------------------------------------------------
    # Net returns
    # --------------------------------------------------------

    costs = turnover * cost_rate

    net_returns = pair_returns - costs


    # --------------------------------------------------------
    # Equity curve
    # --------------------------------------------------------

    equity_curve = np.cumprod(
        1.0 + net_returns
    )


    # --------------------------------------------------------
    # Total return
    # --------------------------------------------------------

    total_return = (
        equity_curve[-1] - 1.0
    )


    # --------------------------------------------------------
    # Maximum drawdown
    # --------------------------------------------------------

    running_max = np.maximum.accumulate(
        equity_curve
    )

    drawdowns = (
        equity_curve / running_max
    ) - 1.0

    maximum_drawdown = float(
        drawdowns.min()
    )


    # --------------------------------------------------------
    # Sharpe ratio
    # --------------------------------------------------------

    return_std = float(
        np.std(net_returns)
    )

    return_mean = float(
        np.mean(net_returns)
    )

    if return_std > 0:

        sharpe_ratio = (
            return_mean
            / return_std
        ) * np.sqrt(252)

    else:

        sharpe_ratio = 0.0


    # --------------------------------------------------------
    # Turnover
    # --------------------------------------------------------

    total_turnover = float(
        np.sum(turnover)
    )


    # --------------------------------------------------------
    # Number of trades
    # --------------------------------------------------------

    trade_changes = np.sum(
        np.abs(
            np.diff(
                np.concatenate(
                    ([0.0], signals)
                )
            )
        ) > 0
    )


    # --------------------------------------------------------
    # Response
    # --------------------------------------------------------

    return {

        "status":
            "success",

        "metrics": {

            "total_return":
                float(total_return),

            "total_return_percent":
                float(total_return * 100),

            "sharpe_ratio":
                float(sharpe_ratio),

            "maximum_drawdown":
                float(maximum_drawdown),

            "maximum_drawdown_percent":
                float(maximum_drawdown * 100),

            "turnover":
                total_turnover,

            "number_of_trades":
                int(trade_changes),

            "fee_bps":
                request.fee_bps,

            "slippage_bps":
                request.slippage_bps,

            "half_spread_bps":
                request.half_spread_bps
        },

        "equity_curve":
            equity_curve.tolist()
    }


@app.post("/multi-pair-backtest")
def multi_pair_backtest(request: MultiPairBacktestRequest):

    if not request.pairs:
        return {"status": "error", "message": "At least one pair is required."}

    if len(request.pairs) > 25:
        return {"status": "error", "message": "At most 25 pairs are allowed per request."}

    pair_results = []
    pair_returns = []

    for pair_request in request.pairs:
        payload = pair_request.model_dump(exclude={"pair"})
        result = backtest(BacktestRequest(**payload))
        if result["status"] != "success":
            return {"status": "error", "pair": pair_request.pair, "message": result["message"]}

        equity = np.asarray(result["equity_curve"], dtype=float)
        returns = np.diff(np.concatenate(([1.0], equity)))
        pair_returns.append(returns)
        pair_results.append({"pair": pair_request.pair, **result})

    if len({len(values) for values in pair_returns}) != 1:
        return {"status": "error", "message": "All pairs must have the same number of periods."}

    portfolio_returns = np.mean(np.stack(pair_returns), axis=0)
    portfolio_equity = np.cumprod(1.0 + portfolio_returns)
    drawdowns = portfolio_equity / np.maximum.accumulate(portfolio_equity) - 1.0
    return_std = float(np.std(portfolio_returns))
    sharpe_ratio = (
        float(np.mean(portfolio_returns)) / return_std * np.sqrt(252)
        if return_std > 0
        else 0.0
    )

    return {
        "status": "success",
        "pair_count": len(pair_results),
        "weighting": "equal_weight",
        "metrics": {
            "total_return": float(portfolio_equity[-1] - 1.0),
            "total_return_percent": float((portfolio_equity[-1] - 1.0) * 100),
            "sharpe_ratio": sharpe_ratio,
            "maximum_drawdown": float(drawdowns.min()),
            "maximum_drawdown_percent": float(drawdowns.min() * 100),
        },
        "equity_curve": portfolio_equity.tolist(),
        "pairs": pair_results,
    }

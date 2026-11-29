from pathlib import Path
import json
import math
import os
from dataclasses import asdict
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from xgboost import XGBClassifier

from quantforge.execution.market_simulator import (
    MarketOrder,
    Side,
    TopOfBook,
    simulate_market_order,
)
from quantforge.research.multi_pair import (
    load_pairs,
    calculate_features,
    select_pairs,
    run_portfolio,
)

# ============================================================
# PROJECT PATHS
# ============================================================

# Render installs the package into site-packages, so paths relative to
# ``__file__`` would point inside the virtualenv rather than the repository.
# The service starts from the repository root, which keeps model assets beside
# the installed package in both local and hosted runs.
PROJECT_FOLDER = Path.cwd().resolve()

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
    title="QuantForge Research API",
    description="Local systematic research, backtest, and Level-1 execution simulation API",
    version="0.3.0"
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
            "http://localhost:5173,http://127.0.0.1:5173,https://quantforge-ml.vercel.app"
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

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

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

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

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
        "message": "Welcome to QuantForge Research API",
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

        "data_frequency":
            "daily bars",

        "research_only":
            True,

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

# ============================================================
# FINAL MULTI-PAIR WALK-FORWARD BACKTEST
# ============================================================

@app.post("/multi-pair-backtest")
def multi_pair_backtest():

    try:
        # --------------------------------------------------------
        # Load all 10 pairs
        # --------------------------------------------------------

        pairs = load_pairs()

        # --------------------------------------------------------
        # Calculate strategy features
        # --------------------------------------------------------

        prepared = {}

        for name, df in pairs.items():
            prepared[name] = calculate_features(df)

        # --------------------------------------------------------
        # 2023:
        # Train 2020-2022
        # Test 2023
        # --------------------------------------------------------

        selected_2023 = select_pairs(
            prepared,
            "2020-01-01",
            "2022-12-31",
        )

        result_2023 = run_portfolio(
            prepared,
            selected_2023,
            "2023-01-01",
            "2023-12-31",
        )

        # --------------------------------------------------------
        # 2024:
        # Train 2020-2023
        # Test 2024
        # --------------------------------------------------------

        selected_2024 = select_pairs(
            prepared,
            "2020-01-01",
            "2023-12-31",
        )

        result_2024 = run_portfolio(
            prepared,
            selected_2024,
            "2024-01-01",
            "2024-12-31",
        )

        if result_2023 is None or result_2024 is None:
            return {
                "status": "error",
                "message": "Walk-forward backtest could not be completed.",
            }

        # --------------------------------------------------------
        # Combine unseen test periods
        # --------------------------------------------------------

        combined = np.concatenate(
            [
                result_2023["net"].to_numpy(),
                result_2024["net"].to_numpy(),
            ]
        )

        equity = np.cumprod(
            1.0 + combined
        )

        total_return = (
            equity[-1] - 1.0
        )

        years = len(combined) / 252.0

        cagr = (
            (1.0 + total_return)
            ** (1.0 / years)
            - 1.0
        )

        volatility = np.std(combined)

        sharpe = (
            np.sqrt(252.0)
            * np.mean(combined)
            / volatility
            if volatility > 0
            else 0.0
        )

        running_max = np.maximum.accumulate(
            equity
        )

        drawdown = (
            equity / running_max
        ) - 1.0

        max_drawdown = float(
            drawdown.min()
        )

        gains = combined[
            combined > 0
        ].sum()

        losses = -combined[
            combined < 0
        ].sum()

        profit_factor = (
            gains / losses
            if losses > 0
            else 0.0
        )

        positive_years = sum(
            value > 0
            for value in [
                result_2023["return"],
                result_2024["return"],
            ]
        )

        return {
            "status": "success",

            "strategy": (
                "Walk-Forward Multi-Pair "
                "Statistical Arbitrage"
            ),

            "metrics": {
                "total_return": float(
                    total_return
                ),

                "total_return_percent": float(
                    total_return * 100
                ),

                "cagr_percent": float(
                    cagr * 100
                ),

                "sharpe_ratio": float(
                    sharpe
                ),

                "maximum_drawdown": float(
                    max_drawdown
                ),

                "maximum_drawdown_percent": float(
                    max_drawdown * 100
                ),

                "profit_factor": float(
                    profit_factor
                ),

                "number_of_trades": int(
                    result_2023["trades"]
                    + result_2024["trades"]
                ),

                "positive_oos_years": int(
                    positive_years
                ),

                "oos_years": 2,

                "cost_bps": 8.0,
            },

            "oos_2023": {
                "return": float(result_2023["return"] * 100),
                "cagr": float(result_2023["cagr"] * 100),
                "sharpe": float(result_2023["sharpe"]),
                "max_drawdown": float(result_2023["max_dd"] * 100),
                "profit_factor": float(result_2023["profit_factor"]),
                "trades": int(result_2023["trades"]),
                "selected_pairs": selected_2023["pair"].tolist(),
            },
            "oos_2024": {
                "return": float(result_2024["return"] * 100),
                "cagr": float(result_2024["cagr"] * 100),
                "sharpe": float(result_2024["sharpe"]),
                "max_drawdown": float(result_2024["max_dd"] * 100),
                "profit_factor": float(result_2024["profit_factor"]),
                "trades": int(result_2024["trades"]),
                "selected_pairs": selected_2024["pair"].tolist(),
            },
            "oos": {
                "2023": {
                    "return_percent": float(
                        result_2023["return"] * 100
                    ),
                    "cagr_percent": float(
                        result_2023["cagr"] * 100
                    ),
                    "sharpe": float(
                        result_2023["sharpe"]
                    ),
                    "max_drawdown_percent": float(
                        result_2023["max_dd"] * 100
                    ),
                    "profit_factor": float(
                        result_2023["profit_factor"]
                    ),
                    "trades": int(
                        result_2023["trades"]
                    ),
                    "selected_pairs": (
                        selected_2023["pair"].tolist()
                    ),
                },

                "2024": {
                    "return_percent": float(
                        result_2024["return"] * 100
                    ),
                    "cagr_percent": float(
                        result_2024["cagr"] * 100
                    ),
                    "sharpe": float(
                        result_2024["sharpe"]
                    ),
                    "max_drawdown_percent": float(
                        result_2024["max_dd"] * 100
                    ),
                    "profit_factor": float(
                        result_2024["profit_factor"]
                    ),
                    "trades": int(
                        result_2024["trades"]
                    ),
                    "selected_pairs": (
                        selected_2024["pair"].tolist()
                    ),
                },
            },

            "equity_curve": equity.tolist(),
        }

    except Exception as error:

        return {
            "status": "error",
            "message": str(error),
        }

class ExecutionQuoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timestamp_ns: int = Field(ge=0)
    bid_price: float = Field(gt=0)
    ask_price: float = Field(gt=0)
    bid_size: float = Field(ge=0)
    ask_size: float = Field(ge=0)


class ExecutionSimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    symbol: str = Field(min_length=1, max_length=32)
    side: Literal["buy", "sell"]
    quantity: float = Field(gt=0)
    submitted_ns: int = Field(ge=0)
    latency_ns: int = Field(default=0, ge=0)
    fee_bps: float = Field(default=0.0, ge=0)
    max_quote_age_ns: int = Field(default=1_000_000, ge=0)
    quotes: list[ExecutionQuoteRequest] = Field(min_length=1, max_length=50_000)


@app.post("/execution/simulate-market-order")
def simulate_market_order_endpoint(request: ExecutionSimulationRequest):
    """Replay one marketable order against timestamped L1 quote snapshots."""
    try:
        order = MarketOrder(
            symbol=request.symbol,
            side=Side(request.side),
            quantity=request.quantity,
            submitted_ns=request.submitted_ns,
        )
        quotes = [
            TopOfBook(
                symbol=request.symbol,
                timestamp_ns=quote.timestamp_ns,
                bid_price=quote.bid_price,
                ask_price=quote.ask_price,
                bid_size=quote.bid_size,
                ask_size=quote.ask_size,
            )
            for quote in request.quotes
        ]
        fill = simulate_market_order(
            order,
            quotes,
            latency_ns=request.latency_ns,
            fee_bps=request.fee_bps,
            max_quote_age_ns=request.max_quote_age_ns,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    payload = asdict(fill)
    payload["side"] = fill.side.value
    return payload

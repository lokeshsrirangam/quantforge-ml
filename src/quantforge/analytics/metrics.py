"""Performance metrics with explicit annualization assumptions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def summarize_backtest(
    results: pd.DataFrame,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float | int]:
    """Summarize net returns; rate inputs are annualized decimals."""
    required = {"net_return", "equity", "drawdown", "turnover"}
    if not required.issubset(results.columns):
        raise ValueError(f"results must contain {sorted(required)}")
    if results.empty:
        raise ValueError("results cannot be empty")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")

    returns = results["net_return"].astype(float)
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("net_return must be finite")
    if (results["equity"] <= 0).any():
        raise ValueError("equity must remain positive")

    volatility = float(returns.std(ddof=0))
    annualized_volatility = volatility * math.sqrt(periods_per_year)
    annualized_sharpe = (
        0.0
        if volatility == 0
        else (float(returns.mean()) - risk_free_rate / periods_per_year)
        / volatility
        * math.sqrt(periods_per_year)
    )
    downside = returns.clip(upper=0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    sortino = (
        0.0
        if downside_deviation == 0
        else (float(returns.mean()) - risk_free_rate / periods_per_year)
        / downside_deviation
        * math.sqrt(periods_per_year)
    )

    total_return = float(results["equity"].iloc[-1] - 1.0)
    cagr = (
        float((1.0 + total_return) ** (periods_per_year / len(returns)) - 1.0)
        if total_return > -1.0
        else -1.0
    )
    max_drawdown = float(results["drawdown"].min())
    gross_wins = float(returns[returns > 0].sum())
    gross_losses = float(-returns[returns < 0].sum())
    profit_factor = gross_wins / gross_losses if gross_losses else 0.0
    calmar = cagr / abs(max_drawdown) if max_drawdown < 0 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_sharpe": float(annualized_sharpe),
        "sortino_ratio": float(sortino),
        "calmar_ratio": float(calmar),
        "max_drawdown": max_drawdown,
        "annualized_volatility": float(annualized_volatility),
        "profit_factor": float(profit_factor),
        "win_rate": float((returns > 0).mean()),
        "turnover": float(results["turnover"].sum()),
        "bars": int(len(results)),
    }

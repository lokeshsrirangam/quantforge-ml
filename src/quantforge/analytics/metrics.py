"""Performance metrics with explicit annualization assumptions."""

import math

import pandas as pd


def summarize_backtest(results: pd.DataFrame, periods_per_year: int = 252) -> dict[str, float]:
    if "net_return" not in results or "equity" not in results or "drawdown" not in results:
        raise ValueError("results must be output from run_pairs_backtest")
    returns = results["net_return"]
    volatility = returns.std(ddof=0)
    sharpe = 0.0 if volatility == 0 else math.sqrt(periods_per_year) * returns.mean() / volatility
    return {
        "total_return": float(results["equity"].iloc[-1] - 1),
        "annualized_sharpe": float(sharpe),
        "max_drawdown": float(results["drawdown"].min()),
        "annualized_volatility": float(volatility * math.sqrt(periods_per_year)),
        "turnover": float(results["turnover"].sum()),
        "bars": int(len(results)),
    }

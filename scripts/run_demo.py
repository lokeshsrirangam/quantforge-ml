"""Run a smoke-test research example. This data is synthetic, not a market claim."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import PairsTradingConfig, create_pairs_signals


def make_demo_prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.date_range("2023-01-01", periods=500, freq="B")
    common = rng.normal(0.0003, 0.01, len(index)).cumsum()
    spread = np.zeros(len(index))
    for bar in range(1, len(index)):
        spread[bar] = 0.88 * spread[bar - 1] + rng.normal(0, 0.012)
    return pd.DataFrame({"asset_a": 100 * np.exp(common + spread / 2), "asset_b": 100 * np.exp(common - spread / 2)}, index=index)


if __name__ == "__main__":
    prices = make_demo_prices()
    signals = create_pairs_signals(prices, PairsTradingConfig())
    results = run_pairs_backtest(signals, fee_bps=5)
    print("My first QuantForge trading project!")
    for metric, value in summarize_backtest(results).items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}: {value}")

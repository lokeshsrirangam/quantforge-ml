from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

data_file = Path("data/processed/ko_pep_daily.csv")

prices = pd.read_csv(
    data_file,
    parse_dates=["date"],
    index_col="date",
)

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
)

signals = create_pairs_signals(prices, config)

results = run_pairs_backtest(
    signals,
    fee_bps=5,
)

metrics = summarize_backtest(results)

print("QuantForge real-data backtest")
print("-----------------------------")
print(f"Total return: {metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {metrics['annualized_sharpe']:.2f}")
print(f"Maximum drawdown: {metrics['max_drawdown'] * 100:.2f}%")
print(f"Turnover: {metrics['turnover']:.2f}")

figure, charts = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

charts[0].plot(results.index, results["equity"], color="blue")
charts[0].axhline(1.0, color="black", linestyle="--")
charts[0].set_title("Pairs-Trading Portfolio Value")
charts[0].set_ylabel("Portfolio value")
charts[0].grid()

charts[1].fill_between(
    results.index,
    results["drawdown"] * 100,
    0,
    color="red",
    alpha=0.4,
)
charts[1].set_title("Portfolio Drawdown")
charts[1].set_xlabel("Date")
charts[1].set_ylabel("Drawdown (%)")
charts[1].grid()

figure.tight_layout()
figure.savefig("real_backtest_results.png", dpi=150)

print("Chart saved as: real_backtest_results.png")

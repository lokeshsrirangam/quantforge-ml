import matplotlib.pyplot as plt
import pandas as pd

from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

prices = pd.read_csv(
    "data/processed/ko_pep_daily.csv",
    parse_dates=["date"],
    index_col="date",
)

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
)

signals = create_pairs_signals(prices, config)

perfect_world_results = run_pairs_backtest(
    signals,
    fee_bps=0,
    slippage_bps=0,
    half_spread_bps=0,
)

realistic_results = run_pairs_backtest(
    signals,
    fee_bps=5,
    slippage_bps=2,
    half_spread_bps=1,
)

perfect_metrics = summarize_backtest(perfect_world_results)
realistic_metrics = summarize_backtest(realistic_results)

print("PERFECT WORLD: NO COSTS")
print(f"Return: {perfect_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {perfect_metrics['annualized_sharpe']:.2f}")
print()

print("MORE REALISTIC COSTS")
print(f"Return: {realistic_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {realistic_metrics['annualized_sharpe']:.2f}")

plt.figure(figsize=(12, 5))

plt.plot(
    perfect_world_results.index,
    perfect_world_results["equity"],
    label="No costs",
)

plt.plot(
    realistic_results.index,
    realistic_results["equity"],
    label="Fees + spread + slippage",
)

plt.axhline(1.0, color="black", linestyle="--")

plt.title("How Trading Costs Change a Strategy")
plt.xlabel("Date")
plt.ylabel("Portfolio value")
plt.legend()
plt.grid()

plt.savefig(
    "trading_cost_comparison.png",
    dpi=150,
    bbox_inches="tight",
)

print("Chart saved as: trading_cost_comparison.png")
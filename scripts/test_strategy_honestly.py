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

split_number = int(len(prices) * 0.80)

practice_prices = prices.iloc[:split_number]
exam_prices = prices.iloc[split_number:]

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
)

practice_signals = create_pairs_signals(practice_prices, config)
practice_results = run_pairs_backtest(practice_signals, fee_bps=5)
practice_metrics = summarize_backtest(practice_results)

exam_signals = create_pairs_signals(exam_prices, config)
exam_results = run_pairs_backtest(exam_signals, fee_bps=5)
exam_metrics = summarize_backtest(exam_results)

print("PRACTICE DATA RESULT")
print(f"Total return: {practice_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {practice_metrics['annualized_sharpe']:.2f}")
print()

print("EXAM DATA RESULT")
print(f"Total return: {exam_metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {exam_metrics['annualized_sharpe']:.2f}")
print()

plt.figure(figsize=(12, 5))

plt.plot(
    practice_results.index,
    practice_results["equity"],
    label="Practice data",
    color="blue",
)

plt.plot(
    exam_results.index,
    exam_results["equity"],
    label="Exam data",
    color="green",
)

plt.axvline(
    exam_prices.index[0],
    color="black",
    linestyle="--",
    label="Final exam starts",
)

plt.title("Honest Strategy Test")
plt.xlabel("Date")
plt.ylabel("Portfolio value")
plt.legend()
plt.grid()

plt.savefig("honest_test.png", dpi=150, bbox_inches="tight")

print("Chart saved as: honest_test.png")
import matplotlib.pyplot as plt

from run_demo import make_demo_prices
from quantforge.analytics.metrics import summarize_backtest
from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

prices = make_demo_prices()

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

plt.figure(figsize=(12, 5))

plt.plot(results.index, results["equity"], label="Strategy money", color="blue")
plt.axhline(1.0, color="black", linestyle="--", label="Starting money")

plt.title("Did My Strategy Make Money?")
plt.xlabel("Date")
plt.ylabel("Portfolio Value")
plt.legend()
plt.grid()

plt.savefig("equity_curve.png", dpi=150, bbox_inches="tight")

print("Chart saved as: equity_curve.png")
print()
print("Strategy report card:")
print(f"Total return: {metrics['total_return'] * 100:.2f}%")
print(f"Sharpe ratio: {metrics['annualized_sharpe']:.2f}")
print(f"Maximum drawdown: {metrics['max_drawdown'] * 100:.2f}%")
print(f"Turnover: {metrics['turnover']:.2f}")
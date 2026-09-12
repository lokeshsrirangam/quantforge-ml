import matplotlib.pyplot as plt

from run_demo import make_demo_prices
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

plt.figure(figsize=(12, 5))

plt.plot(signals.index, signals["z_score"], label="Spread z-score")

plt.axhline(2.0, color="red", linestyle="--", label="Sell/short entry line")
plt.axhline(-2.0, color="green", linestyle="--", label="Buy/long entry line")
plt.axhline(0.0, color="black", linestyle="--", label="Normal line")

plt.title("When the Pairs Strategy Wants to Trade")
plt.xlabel("Date")
plt.ylabel("Z-score")
plt.legend()
plt.grid()

plt.savefig("spread_chart.png", dpi=150, bbox_inches="tight")

print("Chart saved as: spread_chart.png")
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

position = signals["target_position"]

long_entries = (position == 1) & (position.shift(1).fillna(0) != 1)
short_entries = (position == -1) & (position.shift(1).fillna(0) != -1)
exits = (position == 0) & (position.shift(1).fillna(0) != 0)

plt.figure(figsize=(12, 5))

plt.plot(signals.index, signals["asset_a"], label="Asset A price", color="blue")

plt.scatter(
    signals.index[long_entries],
    signals.loc[long_entries, "asset_a"],
    color="green",
    marker="^",
    s=100,
    label="Long Asset A",
)

plt.scatter(
    signals.index[short_entries],
    signals.loc[short_entries, "asset_a"],
    color="red",
    marker="v",
    s=100,
    label="Short Asset A",
)

plt.scatter(
    signals.index[exits],
    signals.loc[exits, "asset_a"],
    color="black",
    marker="o",
    s=50,
    label="Exit",
)

plt.title("QuantForge Pairs-Trading Signals")
plt.xlabel("Date")
plt.ylabel("Asset A Price")
plt.legend()
plt.grid()

plt.savefig("signal_chart.png", dpi=150, bbox_inches="tight")

print("Chart saved as: signal_chart.png")
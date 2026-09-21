from pathlib import Path

import matplotlib.pyplot as plt

from run_demo import make_demo_prices

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


# Get the demo prices
prices = make_demo_prices()


# Create our strategy settings
config = PairsTradingConfig(
    lookback=20,
    entry_z=1.5,
    exit_z=0.5,
    hedge_ratio=1.0,
)


# Calculate the spread and z-score
signals = create_pairs_signals(
    prices,
    config,
)


# Create the chart
plt.figure(figsize=(12, 5))

plt.plot(
    signals.index,
    signals["z_score"],
    label="Z-score",
)

plt.axhline(
    1.5,
    linestyle="--",
    label="Entry +1.5",
)

plt.axhline(
    -1.5,
    linestyle="--",
    label="Entry -1.5",
)

plt.axhline(
    0.5,
    linestyle=":",
    label="Exit +0.5",
)

plt.axhline(
    -0.5,
    linestyle=":",
    label="Exit -0.5",
)

plt.axhline(
    0,
    linestyle="-",
    label="Normal",
)

plt.title(
    "QuantForge — Pair Z-score"
)

plt.xlabel("Date")

plt.ylabel("Z-score")

plt.legend()

plt.grid()

output_file = Path(
    "zscore_demo.png"
)

plt.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight",
)

print(
    f"Chart saved as: {output_file}"
)
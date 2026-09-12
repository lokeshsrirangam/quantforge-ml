from pathlib import Path

import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)

HOLDING_DAYS = 5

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

dataset = pd.DataFrame(index=signals.index)

# Things the computer can know today
dataset["z_score"] = signals["z_score"]
dataset["spread_volatility"] = signals["spread"].rolling(20).std()
dataset["asset_a_return_5d"] = signals["asset_a"].pct_change(5)
dataset["asset_b_return_5d"] = signals["asset_b"].pct_change(5)
dataset["position"] = signals["target_position"]

# This uses future prices only to create the correct answer.
future_a_return = signals["asset_a"].shift(-HOLDING_DAYS) / signals["asset_a"] - 1
future_b_return = signals["asset_b"].shift(-HOLDING_DAYS) / signals["asset_b"] - 1

dataset["future_pair_return"] = (
    dataset["position"]
    * 0.5
    * (future_a_return - future_b_return)
)

# 1 means: this trade would have made money after 5 days.
# 0 means: this trade would have lost money.
dataset["good_trade"] = (dataset["future_pair_return"] > 0).astype(int)

# Keep only days when the strategy wanted to trade.
dataset = dataset[dataset["position"] != 0]

# Remove incomplete rows at the beginning and end.
dataset = dataset.dropna()

output_folder = Path("data/features")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "pairs_ml_dataset.csv"
dataset.to_csv(output_file, index_label="date")

print(f"Created {len(dataset)} ML training examples.")
print(f"Saved file: {output_file}")
print()
print(dataset.head())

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

# Clues the computer knows today
dataset["z_score"] = signals["z_score"]
dataset["absolute_z_score"] = signals["z_score"].abs()
dataset["z_score_change_1d"] = signals["z_score"].diff()

dataset["spread_volatility"] = signals["spread"].rolling(20).std()
dataset["spread_change_1d"] = signals["spread"].diff()

dataset["asset_a_return_1d"] = signals["asset_a"].pct_change(1)
dataset["asset_b_return_1d"] = signals["asset_b"].pct_change(1)

dataset["asset_a_return_5d"] = signals["asset_a"].pct_change(5)
dataset["asset_b_return_5d"] = signals["asset_b"].pct_change(5)

dataset["pair_return_5d"] = 0.5 * (
    dataset["asset_a_return_5d"]
    - dataset["asset_b_return_5d"]
)

dataset["position"] = signals["target_position"]

# Future information is used only to make the answer sheet.
future_a_return = signals["asset_a"].shift(-HOLDING_DAYS) / signals["asset_a"] - 1
future_b_return = signals["asset_b"].shift(-HOLDING_DAYS) / signals["asset_b"] - 1

dataset["future_pair_return"] = (
    dataset["position"]
    * 0.5
    * (future_a_return - future_b_return)
)

dataset["good_trade"] = (dataset["future_pair_return"] > 0).astype(int)

# Keep only rows where the strategy wanted a trade.
dataset = dataset[dataset["position"] != 0]

# Remove rows with missing clues.
dataset = dataset.dropna()

output_folder = Path("data/features")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "pairs_ml_dataset_v2.csv"
dataset.to_csv(output_file, index_label="date")

print(f"Created {len(dataset)} better ML examples.")
print(f"Saved file: {output_file}")
print()
print("Columns:")
print(dataset.columns.tolist())

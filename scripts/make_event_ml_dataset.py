import numpy as np
import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


DATA_PATH = "data/processed/ko_pep_daily.csv"
OUTPUT_PATH = "data/features/event_ml_dataset.csv"

HOLDING_PERIOD = 5

# Current estimated round-trip trading cost:
# 5 bps fee + 2 bps slippage + 1 bp spread
# paid approximately on entry and exit.
ROUND_TRIP_COST = 0.0016


def create_dataset(prices: pd.DataFrame) -> pd.DataFrame:

    config = PairsTradingConfig(
        lookback=20,
        entry_z=1.5,
        exit_z=0.5,
        hedge_ratio=1.0,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    result = signals.copy()

    # --------------------------------------------------
    # Features available at the entry
    # --------------------------------------------------

    result["absolute_z_score"] = (
        result["z_score"].abs()
    )

    result["z_score_change_1d"] = (
        result["z_score"].diff()
    )

    result["spread_change_1d"] = (
        result["spread"].diff()
    )

    result["spread_volatility"] = (
        result["spread"]
        .pct_change()
        .rolling(20)
        .std()
    )

    result["asset_a_return_1d"] = (
        result["asset_a"].pct_change()
    )

    result["asset_b_return_1d"] = (
        result["asset_b"].pct_change()
    )

    result["asset_a_return_5d"] = (
        result["asset_a"].pct_change(5)
    )

    result["asset_b_return_5d"] = (
        result["asset_b"].pct_change(5)
    )

    result["pair_return_5d"] = (
        0.5
        * (
            result["asset_a_return_5d"]
            - result["asset_b_return_5d"]
        )
    )

    # --------------------------------------------------
    # Identify actual entries
    # --------------------------------------------------

    previous_position = (
        result["target_position"]
        .shift(1)
        .fillna(0.0)
    )

    result["entry"] = (
        (result["target_position"] != 0)
        & (
            result["target_position"]
            != previous_position
        )
    )

    # --------------------------------------------------
    # Future returns
    #
    # IMPORTANT:
    # These are only used for the target.
    # They are NOT features.
    # --------------------------------------------------

    future_asset_a = (
        result["asset_a"]
        .shift(-HOLDING_PERIOD)
        / result["asset_a"]
        - 1
    )

    future_asset_b = (
        result["asset_b"]
        .shift(-HOLDING_PERIOD)
        / result["asset_b"]
        - 1
    )

    result["future_pair_return"] = (
        result["target_position"]
        * 0.5
        * (
            future_asset_a
            - future_asset_b
        )
    )

    result["future_net_return"] = (
        result["future_pair_return"]
        - ROUND_TRIP_COST
    )

    # --------------------------------------------------
    # Target
    # --------------------------------------------------

    result["good_trade"] = (
        result["future_net_return"] > 0
    ).astype(int)

    # --------------------------------------------------
    # Keep only actual entry events
    # --------------------------------------------------

    feature_columns = [
        "date",
        "z_score",
        "absolute_z_score",
        "z_score_change_1d",
        "spread_volatility",
        "spread_change_1d",
        "asset_a_return_1d",
        "asset_b_return_1d",
        "asset_a_return_5d",
        "asset_b_return_5d",
        "pair_return_5d",
        "target_position",
        "future_pair_return",
        "future_net_return",
        "good_trade",
    ]

    result = (
        result
        .reset_index()
        .rename(columns={"index": "date"})
    )

    dataset = result.loc[
        result["entry"],
        feature_columns,
    ].copy()

    # Remove rows where the future 5-day outcome
    # is not available.
    dataset = dataset.dropna()

    return dataset


def main():

    prices = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    ).set_index("date")

    dataset = create_dataset(prices)

    dataset.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("=" * 70)
    print("QUANTFORGE EVENT-BASED ML DATASET")
    print("=" * 70)

    print(
        f"Rows: {len(dataset)}"
    )

    print(
        f"Good trades: "
        f"{dataset['good_trade'].sum()}"
    )

    print(
        f"Bad trades: "
        f"{(dataset['good_trade'] == 0).sum()}"
    )

    print(
        f"Positive rate: "
        f"{dataset['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Long entries: "
        f"{(dataset['target_position'] == 1).sum()}"
    )

    print(
        f"Short entries: "
        f"{(dataset['target_position'] == -1).sum()}"
    )

    print()
    print("Columns:")
    print(
        dataset.columns.tolist()
    )

    print()
    print(
        "Average future pair return: "
        f"{dataset['future_pair_return'].mean() * 100:.4f}%"
    )

    print(
        "Average future net return: "
        f"{dataset['future_net_return'].mean() * 100:.4f}%"
    )

    print()
    print(
        f"Saved to: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
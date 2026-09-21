import pandas as pd
import numpy as np


DATA_PATH = "data/processed/ko_pep_daily.csv"

HORIZONS = [3, 5, 10, 20]

ROUND_TRIP_COST = 0.0016


def main():

    prices = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    ).set_index("date")

    prices = prices.sort_index()

    # Use the same production entry logic.
    from quantforge.strategies.pairs_trading import (
        PairsTradingConfig,
        create_pairs_signals,
    )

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

    previous_position = (
        signals["target_position"]
        .shift(1)
        .fillna(0)
    )

    entries = (
        (signals["target_position"] != 0)
        & (
            signals["target_position"]
            != previous_position
        )
    )

    entry_data = signals.loc[
        entries
    ].copy()

    print()
    print("=" * 80)
    print("EVENT HORIZON ANALYSIS")
    print("=" * 80)

    print(
        f"Entry events: {len(entry_data)}"
    )

    for horizon in HORIZONS:

        future_a = (
            signals["asset_a"]
            .shift(-horizon)
            / signals["asset_a"]
            - 1
        )

        future_b = (
            signals["asset_b"]
            .shift(-horizon)
            / signals["asset_b"]
            - 1
        )

        future_pair = (
            entry_data["target_position"]
            * 0.5
            * (
                future_a.loc[entry_data.index]
                - future_b.loc[entry_data.index]
            )
        )

        future_net = (
            future_pair
            - ROUND_TRIP_COST
        )

        valid = future_net.dropna()

        wins = (
            valid > 0
        ).sum()

        win_rate = (
            wins / len(valid)
            if len(valid)
            else 0
        )

        average_return = (
            valid.mean()
            if len(valid)
            else 0
        )

        median_return = (
            valid.median()
            if len(valid)
            else 0
        )

        cumulative = (
            (1 + valid).prod() - 1
            if len(valid)
            else 0
        )

        print()
        print(
            f"HORIZON: {horizon} DAYS"
        )
        print("-" * 50)

        print(
            f"Observations:       {len(valid)}"
        )

        print(
            f"Win Rate:           {win_rate * 100:.2f}%"
        )

        print(
            f"Average Net Return: "
            f"{average_return * 100:.4f}%"
        )

        print(
            f"Median Net Return:  "
            f"{median_return * 100:.4f}%"
        )

        print(
            f"Compounded Return:   "
            f"{cumulative * 100:.3f}%"
        )


if __name__ == "__main__":
    main()
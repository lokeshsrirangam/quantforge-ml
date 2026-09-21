"""Create ML events from the regime-aware statistical arbitrage strategy."""

from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


DATA_PATH = Path("data/processed/ko_pep_daily.csv")
OUTPUT_PATH = Path(
    "data/features/regime_ml_candidates.csv"
)

LOOKBACK = 60
ENTRY_Z = 1.5
EXIT_Z = 0.25

HOLDING_PERIOD = 5

ROUND_TRIP_COST = 0.0016


def load_prices() -> pd.DataFrame:
    prices = pd.read_csv(
        DATA_PATH,
        index_col=0,
        parse_dates=True,
    )

    prices.columns = [
        str(column).strip().lower()
        for column in prices.columns
    ]

    required = {
        "asset_a",
        "asset_b",
    }

    if not required.issubset(
        prices.columns
    ):
        raise ValueError(
            f"Expected columns {sorted(required)}, "
            f"found {list(prices.columns)}"
        )

    return (
        prices[
            ["asset_a", "asset_b"]
        ]
        .dropna()
        .sort_index()
    )


def build_features(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    result = signals.copy()

    result["hedge_ratio_change_1d"] = (
        result["hedge_ratio"].diff()
    )

    result["spread_return_1d"] = (
        result["spread"].diff()
    )

    result["spread_return_5d"] = (
        result["spread"].diff(5)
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
        result["asset_a_return_5d"]
        - result["hedge_ratio"]
        * result["asset_b_return_5d"]
    )

    result["z_score_change_5d"] = (
        result["z_score"].diff(5)
    )

    return result


def create_events(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create one observation for every genuine
    transition from flat to a long/short strategy position.
    """

    position = (
        features["target_position"]
        .fillna(0.0)
    )

    previous_position = (
        position.shift(1)
        .fillna(0.0)
    )

    entry = (
        (position != 0)
        & (previous_position == 0)
    )

    events = features.loc[
        entry
    ].copy()

    events["candidate_position"] = (
        events["target_position"]
    )

    return events


def future_return(
    prices: pd.DataFrame,
    date,
    position: float,
) -> float:
    """Calculate 5-bar forward dollar-neutral pair return."""

    location = prices.index.get_loc(date)

    future_location = (
        location + HOLDING_PERIOD
    )

    if future_location >= len(prices):
        return np.nan

    current_a = prices["asset_a"].iloc[
        location
    ]

    current_b = prices["asset_b"].iloc[
        location
    ]

    future_a = prices["asset_a"].iloc[
        future_location
    ]

    future_b = prices["asset_b"].iloc[
        future_location
    ]

    return_a = (
        future_a / current_a - 1
    )

    return_b = (
        future_b / current_b - 1
    )

    return (
        position
        * 0.5
        * (return_a - return_b)
    )


def main() -> None:

    print("=" * 70)
    print(
        "QUANTFORGE ML — "
        "REGIME-AWARE EVENT DATASET"
    )
    print("=" * 70)

    prices = load_prices()

    config = PairsTradingConfig(
        lookback=LOOKBACK,
        entry_z=ENTRY_Z,
        exit_z=EXIT_Z,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    features = build_features(
        signals
    )

    events = create_events(
        features
    )

    print()
    print(
        f"Raw strategy events: {len(events)}"
    )

    # ---------------------------------------------------------
    # Calculate labels
    # ---------------------------------------------------------

    events["future_pair_return"] = [
        future_return(
            prices,
            date,
            row["candidate_position"],
        )
        for date, row in events.iterrows()
    ]

    events["future_net_return"] = (
        events["future_pair_return"]
        - ROUND_TRIP_COST
    )

    events["good_trade"] = (
        events["future_net_return"] > 0
    ).astype(int)

    # ---------------------------------------------------------
    # ML features
    # ---------------------------------------------------------

    feature_columns = [
        "z_score",
        "absolute_z_score",
        "z_score_change_1d",
        "z_score_change_5d",
        "spread_change_1d",
        "spread_return_1d",
        "spread_return_5d",
        "spread_volatility",
        "hedge_ratio",
        "hedge_ratio_change_1d",
        "half_life",
        "asset_a_return_1d",
        "asset_b_return_1d",
        "asset_a_return_5d",
        "asset_b_return_5d",
        "pair_return_5d",
        "candidate_position",
    ]

    output_columns = (
        feature_columns
        + [
            "future_pair_return",
            "future_net_return",
            "good_trade",
        ]
    )

    events = events[
        output_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # ---------------------------------------------------------
    # IMPORTANT:
    #
    # Don't drop rows just because half-life is unavailable.
    # Half-life is a useful feature, but it shouldn't determine
    # whether an otherwise valid event exists.
    #
    # For ML, fill missing numerical features using training-
    # safe neutral values.
    # ---------------------------------------------------------

    numerical_features = [
        column
        for column in feature_columns
        if column != "candidate_position"
    ]

    events[numerical_features] = (
        events[numerical_features]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    # Use cross-sectional/time-series neutral defaults.
    # These are feature engineering fallbacks, not labels.
    events["half_life"] = (
        events["half_life"]
        .fillna(LOOKBACK / 2)
    )

    events["spread_volatility"] = (
        events["spread_volatility"]
        .fillna(
            events["spread_volatility"]
            .median()
        )
    )

    events["hedge_ratio"] = (
        events["hedge_ratio"]
        .fillna(1.0)
    )

    for column in numerical_features:
        if events[column].isna().any():
            events[column] = (
                events[column]
                .fillna(0.0)
            )

    events = events.dropna(
        subset=[
            "future_pair_return",
            "future_net_return",
            "good_trade",
        ]
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    events.to_csv(
        OUTPUT_PATH,
        index_label="date",
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Events:              {len(events)}"
    )

    print(
        f"Good trades:         "
        f"{events['good_trade'].sum()}"
    )

    print(
        f"Bad trades:          "
        f"{(events['good_trade'] == 0).sum()}"
    )

    print(
        f"Positive rate:       "
        f"{events['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Long events:         "
        f"{(events['candidate_position'] > 0).sum()}"
    )

    print(
        f"Short events:        "
        f"{(events['candidate_position'] < 0).sum()}"
    )

    print(
        f"Average future net:  "
        f"{events['future_net_return'].mean() * 100:.4f}%"
    )

    print(
        f"Median future net:   "
        f"{events['future_net_return'].median() * 100:.4f}%"
    )

    print(
        f"Date range:          "
        f"{events.index.min()} → "
        f"{events.index.max()}"
    )

    print()
    print(
        f"Saved: {OUTPUT_PATH}"
    )

    print()
    print("=" * 70)
    print("FEATURE COUNT")
    print("=" * 70)

    print(
        f"ML features: {len(feature_columns)}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
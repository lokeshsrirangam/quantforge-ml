from pathlib import Path

import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


PROJECT_FOLDER = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_FOLDER
    / "data"
    / "processed"
    / "ko_pep_daily.csv"
)


HOLDING_PERIODS = [3, 5, 10, 20]


print()
print("=" * 70)
print("QuantForge Holding Period Analysis")
print("=" * 70)


# ------------------------------------------------------------
# LOAD PRICE DATA
# ------------------------------------------------------------

prices = pd.read_csv(
    INPUT_FILE,
    parse_dates=["date"],
    index_col="date",
)

prices = prices.sort_index()


# ------------------------------------------------------------
# CREATE PAIRS STRATEGY SIGNALS
# ------------------------------------------------------------

config = PairsTradingConfig(
    lookback=20,
    entry_z=2.0,
    exit_z=0.5,
    hedge_ratio=1.0,
)

signals = create_pairs_signals(
    prices,
    config,
)


# ------------------------------------------------------------
# CREATE BASE DATASET
# ------------------------------------------------------------

dataset = pd.DataFrame(index=signals.index)

dataset["z_score"] = signals["z_score"]
dataset["position"] = signals["target_position"]

dataset = dataset[
    dataset["position"] != 0
].copy()


# ------------------------------------------------------------
# TEST EACH HOLDING PERIOD
# ------------------------------------------------------------

for holding_days in HOLDING_PERIODS:

    future_a_return = (
        signals["asset_a"].shift(-holding_days)
        / signals["asset_a"]
        - 1
    )

    future_b_return = (
        signals["asset_b"].shift(-holding_days)
        / signals["asset_b"]
        - 1
    )

    dataset["future_return"] = (
        dataset["position"]
        * 0.5
        * (
            future_a_return
            - future_b_return
        )
    )

    analysis = dataset.dropna(
        subset=["future_return"]
    ).copy()

    analysis["good_trade"] = (
        analysis["future_return"] > 0
    ).astype(int)

    print()
    print("=" * 70)
    print(
        f"HOLDING PERIOD: {holding_days} DAYS"
    )
    print("=" * 70)

    print()
    print(
        f"Samples: {len(analysis)}"
    )

    print(
        f"Good trades: "
        f"{analysis['good_trade'].sum()}"
    )

    print(
        f"Bad trades: "
        f"{(analysis['good_trade'] == 0).sum()}"
    )

    print(
        f"Good trade rate: "
        f"{analysis['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Average return: "
        f"{analysis['future_return'].mean() * 100:.4f}%"
    )

    print(
        f"Median return: "
        f"{analysis['future_return'].median() * 100:.4f}%"
    )

    print(
        f"Std deviation: "
        f"{analysis['future_return'].std() * 100:.4f}%"
    )


# ------------------------------------------------------------
# Z-SCORE ANALYSIS
# ------------------------------------------------------------

print()
print("=" * 70)
print("Z-SCORE VS FUTURE RETURN")
print("=" * 70)


dataset["z_bucket"] = pd.cut(
    dataset["z_score"],
    bins=[
        -float("inf"),
        -3,
        -2.5,
        -2,
        -1.5,
        1.5,
        2,
        2.5,
        3,
        float("inf"),
    ],
)


for holding_days in HOLDING_PERIODS:

    future_a_return = (
        signals["asset_a"].shift(-holding_days)
        / signals["asset_a"]
        - 1
    )

    future_b_return = (
        signals["asset_b"].shift(-holding_days)
        / signals["asset_b"]
        - 1
    )

    dataset["future_return"] = (
        dataset["position"]
        * 0.5
        * (
            future_a_return
            - future_b_return
        )
    )

    analysis = dataset.dropna(
        subset=["future_return"]
    ).copy()

    print()
    print(
        f"--- {holding_days} DAYS ---"
    )

    grouped = (
        analysis
        .groupby(
            "z_bucket",
            observed=True,
        )["future_return"]
        .agg(
            samples="count",
            average_return="mean",
            median_return="median",
        )
    )

    grouped["average_return"] *= 100
    grouped["median_return"] *= 100

    print(
        grouped.round(4)
    )


# ------------------------------------------------------------
# FINISH
# ------------------------------------------------------------

print()
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print()
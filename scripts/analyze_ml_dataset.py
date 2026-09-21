from pathlib import Path

import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_FOLDER
    / "data"
    / "features"
    / "pairs_ml_dataset.csv"
)


FEATURES = [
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
    "position",
]


print()
print("=" * 70)
print("QuantForge ML Dataset Analysis")
print("=" * 70)

dataset = pd.read_csv(DATASET_FILE)

print()
print("Dataset shape:")
print(dataset.shape)

print()
print("Columns:")
print(dataset.columns.tolist())


# ------------------------------------------------------------
# TARGET DISTRIBUTION
# ------------------------------------------------------------

print()
print("=" * 70)
print("TARGET DISTRIBUTION")
print("=" * 70)

print(
    dataset["good_trade"].value_counts()
)

print()

print(
    dataset["good_trade"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ------------------------------------------------------------
# BASIC STATISTICS
# ------------------------------------------------------------

print()
print("=" * 70)
print("FEATURE STATISTICS")
print("=" * 70)

print(
    dataset[FEATURES]
    .describe()
    .T[
        [
            "mean",
            "std",
            "min",
            "max",
        ]
    ]
)


# ------------------------------------------------------------
# CORRELATION WITH TARGET
# ------------------------------------------------------------

print()
print("=" * 70)
print("FEATURE CORRELATION WITH TARGET")
print("=" * 70)

correlations = (
    dataset[FEATURES + ["good_trade"]]
    .corr()["good_trade"]
    .drop("good_trade")
    .sort_values(
        key=lambda x: x.abs(),
        ascending=False,
    )
)

for feature, value in correlations.items():
    print(
        f"{feature:25s} {value:+.4f}"
    )


# ------------------------------------------------------------
# PERFORMANCE BY Z-SCORE
# ------------------------------------------------------------

print()
print("=" * 70)
print("GOOD TRADE RATE BY Z-SCORE")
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

z_analysis = (
    dataset
    .groupby("z_bucket", observed=True)["good_trade"]
    .agg(
        samples="count",
        good_trade_rate="mean",
    )
)

z_analysis["good_trade_rate"] *= 100

print(z_analysis.round(2))


# ------------------------------------------------------------
# PERFORMANCE BY POSITION
# ------------------------------------------------------------

print()
print("=" * 70)
print("GOOD TRADE RATE BY POSITION")
print("=" * 70)

position_analysis = (
    dataset
    .groupby("position")["good_trade"]
    .agg(
        samples="count",
        good_trade_rate="mean",
    )
)

position_analysis["good_trade_rate"] *= 100

print(
    position_analysis.round(2)
)


# ------------------------------------------------------------
# FUTURE RETURN
# ------------------------------------------------------------

print()
print("=" * 70)
print("FUTURE PAIR RETURN")
print("=" * 70)

print(
    dataset["future_pair_return"]
    .describe()
)

print()

print(
    "Average future pair return:",
    round(
        dataset["future_pair_return"].mean(),
        6,
    ),
)

print(
    "Median future pair return:",
    round(
        dataset["future_pair_return"].median(),
        6,
    ),
)


# ------------------------------------------------------------
# SIMPLE BASELINE
# ------------------------------------------------------------

print()
print("=" * 70)
print("SIMPLE BASELINE")
print("=" * 70)

majority_class = (
    dataset["good_trade"]
    .mode()[0]
)

baseline_accuracy = (
    dataset["good_trade"]
    == majority_class
).mean()

print(
    f"Majority class: {majority_class}"
)

print(
    f"Baseline accuracy: "
    f"{baseline_accuracy * 100:.2f}%"
)


# ------------------------------------------------------------
# FINISH
# ------------------------------------------------------------

print()
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
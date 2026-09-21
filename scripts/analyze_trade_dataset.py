"""
Analyze the completed trade-level ML dataset.

This script does NOT train ML.

It checks:
1. Overall trade performance
2. Long vs short trades
3. Entry z-score buckets
4. Holding-period buckets
5. Feature relationship with trade returns
6. Feature relationship with winning trades
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/features/pairs_ml_dataset.csv"
)


def print_section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:

    # ========================================================
    # LOAD DATA
    # ========================================================

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["entry_date", "exit_date"],
    )

    print_section("QUANTFORGE — TRADE ANALYSIS")

    print(f"Trades: {len(df)}")

    print(
        f"Period: "
        f"{df['entry_date'].min().date()} -> "
        f"{df['exit_date'].max().date()}"
    )

    # ========================================================
    # BASIC PERFORMANCE
    # ========================================================

    print_section("1. OVERALL PERFORMANCE")

    returns = df["trade_return"]

    print(
        f"Win rate: "
        f"{df['good_trade'].mean() * 100:.2f}%"
    )

    print(
        f"Average return: "
        f"{returns.mean() * 100:.4f}%"
    )

    print(
        f"Median return: "
        f"{returns.median() * 100:.4f}%"
    )

    print(
        f"Standard deviation: "
        f"{returns.std() * 100:.4f}%"
    )

    print(
        f"Best trade: "
        f"{returns.max() * 100:.4f}%"
    )

    print(
        f"Worst trade: "
        f"{returns.min() * 100:.4f}%"
    )

    # Compound all completed trades
    cumulative_return = (
        (1 + returns).prod() - 1
    )

    print(
        f"Compounded return: "
        f"{cumulative_return * 100:.2f}%"
    )

    # Average winner / loser
    winners = returns[returns > 0]
    losers = returns[returns <= 0]

    print()

    print(
        f"Average winning trade: "
        f"{winners.mean() * 100:.4f}%"
    )

    print(
        f"Average losing trade: "
        f"{losers.mean() * 100:.4f}%"
    )

    # Profit factor
    gross_profit = winners.sum()
    gross_loss = abs(losers.sum())

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = np.inf

    print(
        f"Profit factor: "
        f"{profit_factor:.3f}"
    )

    # ========================================================
    # LONG VS SHORT
    # ========================================================

    print_section("2. LONG VS SHORT")

    direction = (
        df.groupby("position")
        .agg(
            trades=("trade_return", "count"),
            win_rate=("good_trade", "mean"),
            avg_return=("trade_return", "mean"),
            median_return=("trade_return", "median"),
            best_trade=("trade_return", "max"),
            worst_trade=("trade_return", "min"),
            avg_holding=("holding_bars", "mean"),
        )
    )

    direction["win_rate"] *= 100
    direction["avg_return"] *= 100
    direction["median_return"] *= 100
    direction["best_trade"] *= 100
    direction["worst_trade"] *= 100

    print(direction)

    # ========================================================
    # Z-SCORE BUCKETS
    # ========================================================

    print_section("3. ENTRY Z-SCORE BUCKETS")

    z_bins = [
        -np.inf,
        -3.0,
        -2.5,
        -2.0,
        -1.5,
        1.5,
        2.0,
        2.5,
        3.0,
        np.inf,
    ]

    z_labels = [
        "< -3",
        "-3 to -2.5",
        "-2.5 to -2",
        "-2 to -1.5",
        "-1.5 to +1.5",
        "+1.5 to +2",
        "+2 to +2.5",
        "+2.5 to +3",
        "> +3",
    ]

    df["z_bucket"] = pd.cut(
        df["z_score"],
        bins=z_bins,
        labels=z_labels,
        include_lowest=True,
    )

    z_analysis = (
        df.groupby(
            "z_bucket",
            observed=False,
        )
        .agg(
            trades=("trade_return", "count"),
            win_rate=("good_trade", "mean"),
            avg_return=("trade_return", "mean"),
            median_return=("trade_return", "median"),
        )
    )

    z_analysis["win_rate"] *= 100
    z_analysis["avg_return"] *= 100
    z_analysis["median_return"] *= 100

    print(z_analysis)

    # ========================================================
    # ABSOLUTE Z-SCORE
    # ========================================================

    print_section("4. ABSOLUTE Z-SCORE")

    abs_z_bins = [
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        3.0,
        np.inf,
    ]

    abs_z_labels = [
        "1.50-1.75",
        "1.75-2.00",
        "2.00-2.25",
        "2.25-2.50",
        "2.50-3.00",
        ">3.00",
    ]

    df["abs_z_bucket"] = pd.cut(
        df["absolute_z_score"],
        bins=abs_z_bins,
        labels=abs_z_labels,
        include_lowest=True,
    )

    abs_z_analysis = (
        df.groupby(
            "abs_z_bucket",
            observed=False,
        )
        .agg(
            trades=("trade_return", "count"),
            win_rate=("good_trade", "mean"),
            avg_return=("trade_return", "mean"),
            median_return=("trade_return", "median"),
        )
    )

    abs_z_analysis["win_rate"] *= 100
    abs_z_analysis["avg_return"] *= 100
    abs_z_analysis["median_return"] *= 100

    print(abs_z_analysis)

    # ========================================================
    # HOLDING PERIOD
    # ========================================================

    print_section("5. HOLDING PERIOD")

    hold_bins = [
        0,
        3,
        5,
        10,
        15,
        20,
        np.inf,
    ]

    hold_labels = [
        "1-3",
        "4-5",
        "6-10",
        "11-15",
        "16-20",
        "21+",
    ]

    df["holding_bucket"] = pd.cut(
        df["holding_bars"],
        bins=hold_bins,
        labels=hold_labels,
        include_lowest=True,
    )

    holding_analysis = (
        df.groupby(
            "holding_bucket",
            observed=False,
        )
        .agg(
            trades=("trade_return", "count"),
            win_rate=("good_trade", "mean"),
            avg_return=("trade_return", "mean"),
            median_return=("trade_return", "median"),
        )
    )

    holding_analysis["win_rate"] *= 100
    holding_analysis["avg_return"] *= 100
    holding_analysis["median_return"] *= 100

    print(holding_analysis)

    # ========================================================
    # FEATURE CORRELATIONS
    # ========================================================

    print_section("6. FEATURE CORRELATION WITH TRADE RETURN")

    feature_columns = [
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

    return_correlations = (
        df[feature_columns + ["trade_return"]]
        .corr()["trade_return"]
        .drop("trade_return")
        .sort_values(
            key=lambda x: x.abs(),
            ascending=False,
        )
    )

    print(return_correlations)

    # ========================================================
    # FEATURE CORRELATION WITH WINNING TRADE
    # ========================================================

    print_section("7. FEATURE CORRELATION WITH WIN/LOSS")

    win_correlations = (
        df[feature_columns + ["good_trade"]]
        .corr()["good_trade"]
        .drop("good_trade")
        .sort_values(
            key=lambda x: x.abs(),
            ascending=False,
        )
    )

    print(win_correlations)

    # ========================================================
    # YEARLY PERFORMANCE
    # ========================================================

    print_section("8. YEARLY PERFORMANCE")

    df["year"] = df["entry_date"].dt.year

    yearly = (
        df.groupby("year")
        .agg(
            trades=("trade_return", "count"),
            win_rate=("good_trade", "mean"),
            avg_return=("trade_return", "mean"),
            median_return=("trade_return", "median"),
        )
    )

    yearly["win_rate"] *= 100
    yearly["avg_return"] *= 100
    yearly["median_return"] *= 100

    print(yearly)

    # ========================================================
    # BEST / WORST TRADES
    # ========================================================

    print_section("9. BEST 10 TRADES")

    print(
        df[
            [
                "entry_date",
                "exit_date",
                "holding_bars",
                "position",
                "z_score",
                "trade_return",
            ]
        ]
        .sort_values(
            "trade_return",
            ascending=False,
        )
        .head(10)
        .to_string(index=False)
    )

    print_section("10. WORST 10 TRADES")

    print(
        df[
            [
                "entry_date",
                "exit_date",
                "holding_bars",
                "position",
                "z_score",
                "trade_return",
            ]
        ]
        .sort_values(
            "trade_return",
            ascending=True,
        )
        .head(10)
        .to_string(index=False)
    )

    print_section("ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
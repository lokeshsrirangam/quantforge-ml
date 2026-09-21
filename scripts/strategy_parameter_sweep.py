from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


# ============================================================
# SETTINGS
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_FOLDER
    / "data"
    / "processed"
    / "ko_pep_daily.csv"
)

ENTRY_Z_VALUES = [
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
]

HOLDING_PERIODS = [
    3,
    5,
    10,
    20,
]

LOOKBACK = 20
EXIT_Z = 0.5
HEDGE_RATIO = 1.0


# ============================================================
# LOAD DATA
# ============================================================

prices = pd.read_csv(
    INPUT_FILE,
)

prices["date"] = pd.to_datetime(
    prices["date"],
    utc=True,
)

prices = prices.set_index(
    "date"
)

prices = prices.sort_index()


# ============================================================
# CREATE SPREAD
# ============================================================

config = PairsTradingConfig(
    lookback=LOOKBACK,
    entry_z=2.0,
    exit_z=EXIT_Z,
    hedge_ratio=HEDGE_RATIO,
)

signals = create_pairs_signals(
    prices,
    config,
)


# ============================================================
# CALCULATE Z-SCORE
# ============================================================

z_score = signals["z_score"]

spread = signals["spread"]


# ============================================================
# RESULTS
# ============================================================

results = []


print()
print("=" * 80)
print("QuantForge Strategy Parameter Sweep")
print("=" * 80)

print()
print(
    f"Entry Z values: {ENTRY_Z_VALUES}"
)

print(
    f"Holding periods: {HOLDING_PERIODS}"
)


# ============================================================
# TEST EACH COMBINATION
# ============================================================

for entry_z in ENTRY_Z_VALUES:

    # --------------------------------------------------------
    # Candidate position
    # --------------------------------------------------------

    position = pd.Series(
        0.0,
        index=signals.index,
    )

    # Negative spread deviation
    # Long A / Short B
    position.loc[
        z_score <= -entry_z
    ] = 1.0

    # Positive spread deviation
    # Short A / Long B
    position.loc[
        z_score >= entry_z
    ] = -1.0


    for holding_days in HOLDING_PERIODS:

        # ----------------------------------------------------
        # Future returns
        # ----------------------------------------------------

        future_a_return = (
            signals["asset_a"]
            .shift(-holding_days)
            / signals["asset_a"]
            - 1
        )

        future_b_return = (
            signals["asset_b"]
            .shift(-holding_days)
            / signals["asset_b"]
            - 1
        )


        future_return = (
            position
            * 0.5
            * (
                future_a_return
                - future_b_return
            )
        )


        # ----------------------------------------------------
        # Candidate trades only
        # ----------------------------------------------------

        trade_data = pd.DataFrame(
            {
                "position": position,
                "future_return": future_return,
            }
        )

        trade_data = trade_data[
            trade_data["position"] != 0
        ]

        trade_data = trade_data.dropna()


        if len(trade_data) == 0:
            continue


        # ----------------------------------------------------
        # Win rate
        # ----------------------------------------------------

        win_rate = (
            trade_data["future_return"] > 0
        ).mean()


        # ----------------------------------------------------
        # Average / median return
        # ----------------------------------------------------

        average_return = (
            trade_data["future_return"].mean()
        )

        median_return = (
            trade_data["future_return"].median()
        )


        # ----------------------------------------------------
        # Sharpe-like statistic
        #
        # This is a trade-level diagnostic, not a full
        # daily portfolio Sharpe ratio.
        # ----------------------------------------------------

        return_std = (
            trade_data["future_return"].std()
        )

        if return_std > 0:

            sharpe = (
                average_return
                / return_std
            ) * np.sqrt(
                len(trade_data)
            )

        else:

            sharpe = np.nan


        # ----------------------------------------------------
        # Cumulative return
        #
        # Sequential candidate returns are compounded.
        # This is a diagnostic only because candidate trades
        # can overlap.
        # ----------------------------------------------------

        cumulative_return = (
            (1 + trade_data["future_return"])
            .prod()
            - 1
        )


        # ----------------------------------------------------
        # Maximum drawdown
        # ----------------------------------------------------

        equity = (
            1
            + trade_data["future_return"]
        ).cumprod()

        running_peak = equity.cummax()

        drawdown = (
            equity / running_peak
        ) - 1

        maximum_drawdown = (
            drawdown.min()
        )


        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        results.append(
            {
                "entry_z": entry_z,
                "holding_days": holding_days,
                "trades": len(trade_data),
                "win_rate": win_rate,
                "average_return": average_return,
                "median_return": median_return,
                "cumulative_return": cumulative_return,
                "sharpe": sharpe,
                "max_drawdown": maximum_drawdown,
            }
        )


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# DISPLAY FULL RESULTS
# ============================================================

print()
print("=" * 80)
print("ALL RESULTS")
print("=" * 80)

display_df = results_df.copy()

display_df["win_rate"] *= 100
display_df["average_return"] *= 100
display_df["median_return"] *= 100
display_df["cumulative_return"] *= 100
display_df["max_drawdown"] *= 100

print(
    display_df.round(3).to_string(
        index=False
    )
)


# ============================================================
# SORT BY AVERAGE RETURN
# ============================================================

print()
print("=" * 80)
print("SORTED BY AVERAGE RETURN")
print("=" * 80)

sorted_average = (
    display_df
    .sort_values(
        "average_return",
        ascending=False,
    )
)

print(
    sorted_average.head(10).round(3).to_string(
        index=False
    )
)


# ============================================================
# SORT BY WIN RATE
# ============================================================

print()
print("=" * 80)
print("SORTED BY WIN RATE")
print("=" * 80)

sorted_win_rate = (
    display_df
    .sort_values(
        "win_rate",
        ascending=False,
    )
)

print(
    sorted_win_rate.head(10).round(3).to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_file = (
    PROJECT_FOLDER
    / "data"
    / "features"
    / "strategy_parameter_sweep.csv"
)

results_df.to_csv(
    output_file,
    index=False,
)

print()
print("=" * 80)
print("RESULTS SAVED")
print("=" * 80)

print(
    output_file
)

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print()
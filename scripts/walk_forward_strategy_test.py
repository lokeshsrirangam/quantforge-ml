from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT SETTINGS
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

prices = prices.set_index("date")
prices = prices.sort_index()


# ============================================================
# CREATE SPREAD / Z-SCORE
# ============================================================

log_a = np.log(
    prices["asset_a"]
)

log_b = np.log(
    prices["asset_b"]
)

spread = log_a - log_b

rolling_mean = (
    spread
    .rolling(
        20,
        min_periods=20,
    )
    .mean()
)

rolling_std = (
    spread
    .rolling(
        20,
        min_periods=20,
    )
    .std(
        ddof=0
    )
)

z_score = (
    spread - rolling_mean
) / rolling_std.replace(
    0,
    np.nan,
)


# ============================================================
# FUTURE RETURNS
# ============================================================

future_returns = {}

for holding_days in HOLDING_PERIODS:

    future_a = (
        prices["asset_a"]
        .shift(-holding_days)
        / prices["asset_a"]
        - 1
    )

    future_b = (
        prices["asset_b"]
        .shift(-holding_days)
        / prices["asset_b"]
        - 1
    )

    future_returns[holding_days] = (
        future_a - future_b
    )


# ============================================================
# GENERATE NON-OVERLAPPING TRADES
# ============================================================

def generate_trades(
    start_date,
    end_date,
    entry_z,
    holding_days,
):

    dates = prices.index

    start_position = dates.searchsorted(
    pd.Timestamp(start_date, tz="UTC")
)

    end_position = dates.searchsorted(
    pd.Timestamp(end_date, tz="UTC")
)
    

    candidate_dates = dates[
        start_position:end_position
    ]

    trades = []

    next_available_index = (
        start_position
    )

    for date in candidate_dates:

        current_index = (
            dates.searchsorted(date)
        )

        # ----------------------------------------------------
        # Prevent overlapping trades
        # ----------------------------------------------------

        if current_index < next_available_index:
            continue

        z = z_score.loc[date]

        if pd.isna(z):
            continue

        # ----------------------------------------------------
        # Determine direction
        # ----------------------------------------------------

        if z <= -entry_z:

            position = 1.0

        elif z >= entry_z:

            position = -1.0

        else:

            continue

        # ----------------------------------------------------
        # Exit index
        # ----------------------------------------------------

        exit_index = (
            current_index
            + holding_days
        )

        if exit_index >= len(dates):
            continue

        exit_date = dates[
            exit_index
        ]
        if exit_date >= pd.Timestamp(
          end_date,
          tz="UTC"
        ):
            continue

        # ----------------------------------------------------
        # Calculate trade return
        # ----------------------------------------------------

        pair_return = (
            future_returns[
                holding_days
            ].loc[date]
        )

        trade_return = (
            position
            * 0.5
            * pair_return
        )

        if pd.isna(trade_return):
            continue

        trades.append(
            {
                "entry_date": date,
                "exit_date": exit_date,
                "position": position,
                "z_score": z,
                "return": trade_return,
            }
        )

        # ----------------------------------------------------
        # Block overlapping trades
        # ----------------------------------------------------

        next_available_index = (
            exit_index
        )

    return pd.DataFrame(trades)


# ============================================================
# PERFORMANCE
# ============================================================

def calculate_performance(
    trades,
):

    if len(trades) == 0:

        return {
            "trades": 0,
            "win_rate": np.nan,
            "average_return": np.nan,
            "cumulative_return": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }

    returns = trades["return"]

    win_rate = (
        returns > 0
    ).mean()

    average_return = (
        returns.mean()
    )

    cumulative_return = (
        (1 + returns)
        .prod()
        - 1
    )

    if returns.std() > 0:

        sharpe = (
            returns.mean()
            / returns.std()
        ) * np.sqrt(
            len(returns)
        )

    else:

        sharpe = np.nan

    equity = (
        1 + returns
    ).cumprod()

    peak = equity.cummax()

    drawdown = (
        equity / peak
    ) - 1

    max_drawdown = (
        drawdown.min()
    )

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "average_return": average_return,
        "cumulative_return": cumulative_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# TRAIN / TEST PERIODS
# ============================================================

periods = [

    {
        "name": "Period 1",
        "train_start": "2020-01-01",
        "train_end": "2022-01-01",
        "test_start": "2022-01-01",
        "test_end": "2023-01-01",
    },

    {
        "name": "Period 2",
        "train_start": "2020-01-01",
        "train_end": "2023-01-01",
        "test_start": "2023-01-01",
        "test_end": "2025-01-01",
    },
]


# ============================================================
# WALK-FORWARD TEST
# ============================================================

all_results = []


print()
print("=" * 80)
print("QuantForge Walk-Forward Strategy Test")
print("=" * 80)


for period in periods:

    print()
    print("=" * 80)
    print(
        period["name"]
    )
    print("=" * 80)

    print()
    print(
        "Training:",
        period["train_start"],
        "->",
        period["train_end"],
    )

    print(
        "Testing :",
        period["test_start"],
        "->",
        period["test_end"],
    )


    # --------------------------------------------------------
    # TRAINING GRID
    # --------------------------------------------------------

    training_results = []

    for entry_z in ENTRY_Z_VALUES:

        for holding_days in HOLDING_PERIODS:

            trades = generate_trades(
                period["train_start"],
                period["train_end"],
                entry_z,
                holding_days,
            )

            performance = (
                calculate_performance(
                    trades
                )
            )

            training_results.append(
                {
                    "entry_z": entry_z,
                    "holding_days": holding_days,
                    **performance,
                }
            )


    training_df = pd.DataFrame(
        training_results
    )


    # --------------------------------------------------------
    # SELECT USING TRAINING DATA ONLY
    # --------------------------------------------------------

    valid_training = (
        training_df
        .dropna(
            subset=[
                "sharpe"
            ]
        )
        .sort_values(
            "sharpe",
            ascending=False,
        )
    )


    selected = (
        valid_training.iloc[0]
    )


    selected_entry_z = (
        float(
            selected["entry_z"]
        )
    )

    selected_holding_days = (
        int(
            selected["holding_days"]
        )
    )


    print()
    print(
        "Selected parameters:"
    )

    print(
        f"Entry Z: "
        f"{selected_entry_z}"
    )

    print(
        f"Holding days: "
        f"{selected_holding_days}"
    )

    print()
    print(
        "Training performance:"
    )

    print(
        f"Trades: "
        f"{int(selected['trades'])}"
    )

    print(
        f"Win rate: "
        f"{selected['win_rate'] * 100:.2f}%"
    )

    print(
        f"Average return: "
        f"{selected['average_return'] * 100:.4f}%"
    )

    print(
        f"Sharpe: "
        f"{selected['sharpe']:.3f}"
    )


    # --------------------------------------------------------
    # TEST THE SELECTED PARAMETERS
    # --------------------------------------------------------

    test_trades = generate_trades(
        period["test_start"],
        period["test_end"],
        selected_entry_z,
        selected_holding_days,
    )

    test_performance = (
        calculate_performance(
            test_trades
        )
    )


    print()
    print(
        "OUT-OF-SAMPLE TEST"
    )

    print(
        f"Trades: "
        f"{test_performance['trades']}"
    )

    print(
        f"Win rate: "
        f"{test_performance['win_rate'] * 100:.2f}%"
    )

    print(
        f"Average return: "
        f"{test_performance['average_return'] * 100:.4f}%"
    )

    print(
        f"Cumulative return: "
        f"{test_performance['cumulative_return'] * 100:.2f}%"
    )

    print(
        f"Sharpe: "
        f"{test_performance['sharpe']:.3f}"
    )

    print(
        f"Max drawdown: "
        f"{test_performance['max_drawdown'] * 100:.2f}%"
    )


    all_results.append(
        {
            "period": period["name"],
            "entry_z": selected_entry_z,
            "holding_days": selected_holding_days,
            **test_performance,
        }
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

results_df = pd.DataFrame(
    all_results
)


print()
print("=" * 80)
print("WALK-FORWARD SUMMARY")
print("=" * 80)

summary = results_df.copy()

summary["win_rate"] *= 100
summary["average_return"] *= 100
summary["cumulative_return"] *= 100
summary["max_drawdown"] *= 100

print(
    summary.round(3).to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

output_file = (
    PROJECT_FOLDER
    / "data"
    / "features"
    / "walk_forward_results.csv"
)

results_df.to_csv(
    output_file,
    index=False,
)

print()
print(
    "Results saved to:"
)

print(
    output_file
)

print()
print("=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
print()
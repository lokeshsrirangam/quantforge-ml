"""
QuantForge — Maximum Holding Period Analysis

Tests the current pairs strategy with different maximum holding periods.

Entry:
    z-score <= -1.5  -> Long A / Short B
    z-score >= +1.5  -> Short A / Long B

Exit:
    abs(z-score) <= 0.5

Maximum holding periods tested:
    3, 5, 7, 10, 15, 20 days

Transaction cost:
    5 bps per entry
    5 bps per exit
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

DATA_PATH = Path(
    "data/processed/ko_pep_daily.csv"
)

LOOKBACK = 20
ENTRY_Z = 1.5
EXIT_Z = 0.5

FEE_RATE = 0.0005  # 5 bps

MAX_HOLDING_PERIODS = [
    3,
    5,
    7,
    10,
    15,
    20,
]


# ============================================================
# LOAD DATA
# ============================================================

def load_prices() -> pd.DataFrame:

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
    )

    df["date"] = (
        df["date"]
        .dt.tz_localize(None)
    )

    df = (
        df
        .sort_values("date")
        .set_index("date")
    )

    df = df[
        ["asset_a", "asset_b"]
    ].dropna()

    return df


# ============================================================
# CREATE Z-SCORE
# ============================================================

def create_signals(
    prices: pd.DataFrame,
) -> pd.DataFrame:

    result = prices.copy()

    # --------------------------------------------------------
    # Spread
    # --------------------------------------------------------

    result["spread"] = (
        np.log(result["asset_a"])
        - np.log(result["asset_b"])
    )

    # --------------------------------------------------------
    # Rolling statistics
    # --------------------------------------------------------

    rolling_mean = (
        result["spread"]
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK,
        )
        .mean()
    )

    rolling_std = (
        result["spread"]
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK,
        )
        .std(ddof=0)
    )

    result["z_score"] = (
        result["spread"] - rolling_mean
    ) / rolling_std.replace(
        0,
        np.nan,
    )

    return result


# ============================================================
# RUN ONE STRATEGY
# ============================================================

def run_strategy(
    data: pd.DataFrame,
    max_holding: int,
) -> list[dict]:

    position = 0

    entry_date = None
    entry_index = None

    trades = []

    # --------------------------------------------------------
    # Iterate through data
    # --------------------------------------------------------

    for i in range(
        len(data) - 1
    ):

        current_date = data.index[i]

        z = data["z_score"].iloc[i]

        if pd.isna(z):
            continue

        # ====================================================
        # NO POSITION
        # ====================================================

        if position == 0:

            if z <= -ENTRY_Z:

                position = 1

                entry_date = (
                    data.index[i + 1]
                )

                entry_index = i + 1

            elif z >= ENTRY_Z:

                position = -1

                entry_date = (
                    data.index[i + 1]
                )

                entry_index = i + 1

            continue

        # ====================================================
        # EXISTING POSITION
        # ====================================================

        holding_bars = (
            i - entry_index + 1
        )

        should_exit = (
            abs(z) <= EXIT_Z
        )

        should_timeout = (
            holding_bars >= max_holding
        )

        # ----------------------------------------------------
        # Exit
        # ----------------------------------------------------

        if (
            should_exit
            or should_timeout
        ):

            exit_date = (
                data.index[i + 1]
                if i + 1 < len(data)
                else data.index[i]
            )

            # ------------------------------------------------
            # Exposure dates
            # ------------------------------------------------

            exposure_dates = data.index[
                entry_index : i + 1
            ]

            # ------------------------------------------------
            # Daily asset returns
            # ------------------------------------------------

            asset_a_returns = (
                data["asset_a"]
                .pct_change()
                .loc[exposure_dates]
                .fillna(0.0)
            )

            asset_b_returns = (
                data["asset_b"]
                .pct_change()
                .loc[exposure_dates]
                .fillna(0.0)
            )

            # ------------------------------------------------
            # Pair return
            # ------------------------------------------------

            pair_returns = (
                position
                * 0.5
                * (
                    asset_a_returns
                    - asset_b_returns
                )
            )

            # ------------------------------------------------
            # Compound gross return
            # ------------------------------------------------

            gross_growth = (
                1.0 + pair_returns
            ).prod()

            # ------------------------------------------------
            # Transaction costs
            # ------------------------------------------------

            net_growth = (
                gross_growth
                * (1.0 - FEE_RATE)
                * (1.0 - FEE_RATE)
            )

            trade_return = (
                net_growth - 1.0
            )

            trades.append(
                {
                    "entry_date": entry_date,
                    "exit_date": exit_date,
                    "holding_bars": len(
                        exposure_dates
                    ),
                    "position": position,
                    "entry_z": data[
                        "z_score"
                    ].iloc[
                        entry_index - 1
                    ],
                    "trade_return": trade_return,
                    "exit_reason": (
                        "z_exit"
                        if should_exit
                        else "max_holding"
                    ),
                }
            )

            # ------------------------------------------------
            # Reset
            # ------------------------------------------------

            position = 0
            entry_date = None
            entry_index = None

    return trades


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(
    trades: pd.DataFrame,
) -> dict:

    if trades.empty:
        return {
            "trades": 0,
            "win_rate": np.nan,
            "avg_return": np.nan,
            "profit_factor": np.nan,
            "compound_return": np.nan,
        }

    returns = trades[
        "trade_return"
    ]

    winners = returns[
        returns > 0
    ]

    losers = returns[
        returns <= 0
    ]

    gross_profit = (
        winners.sum()
    )

    gross_loss = abs(
        losers.sum()
    )

    if gross_loss > 0:
        profit_factor = (
            gross_profit
            / gross_loss
        )
    else:
        profit_factor = np.inf

    compound_return = (
        (1 + returns).prod()
        - 1
    )

    # --------------------------------------------------------
    # Trade-level Sharpe
    # --------------------------------------------------------

    if returns.std(ddof=1) > 0:
        sharpe = (
            returns.mean()
            / returns.std(ddof=1)
            * np.sqrt(len(returns))
        )
    else:
        sharpe = np.nan

    # --------------------------------------------------------
    # Maximum drawdown from trade equity
    # --------------------------------------------------------

    equity = (
        1 + returns
    ).cumprod()

    running_max = (
        equity.cummax()
    )

    drawdown = (
        equity / running_max
        - 1
    )

    max_drawdown = (
        drawdown.min()
    )

    return {
        "trades": len(trades),
        "win_rate": (
            returns.gt(0).mean()
        ),
        "avg_return": returns.mean(),
        "median_return": returns.median(),
        "profit_factor": profit_factor,
        "compound_return": compound_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "avg_holding": trades[
            "holding_bars"
        ].mean(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print(
        "QUANTFORGE — MAXIMUM HOLDING PERIOD ANALYSIS"
    )
    print("=" * 80)

    prices = load_prices()

    print()
    print(
        f"Rows: {len(prices)}"
    )

    print(
        f"Period: "
        f"{prices.index.min().date()} -> "
        f"{prices.index.max().date()}"
    )

    data = create_signals(
        prices
    )

    results = []

    all_trades = {}

    # ========================================================
    # TEST EACH HOLDING PERIOD
    # ========================================================

    for max_holding in MAX_HOLDING_PERIODS:

        trades = run_strategy(
            data,
            max_holding,
        )

        trades_df = pd.DataFrame(
            trades
        )

        all_trades[
            max_holding
        ] = trades_df

        metrics = calculate_metrics(
            trades_df
        )

        metrics[
            "max_holding"
        ] = max_holding

        results.append(
            metrics
        )

    # ========================================================
    # RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df[
        [
            "max_holding",
            "trades",
            "win_rate",
            "avg_return",
            "median_return",
            "profit_factor",
            "compound_return",
            "sharpe",
            "max_drawdown",
            "avg_holding",
        ]
    ]

    display_df = (
        results_df.copy()
    )

    display_df[
        "win_rate"
    ] *= 100

    display_df[
        "avg_return"
    ] *= 100

    display_df[
        "median_return"
    ] *= 100

    display_df[
        "compound_return"
    ] *= 100

    display_df[
        "max_drawdown"
    ] *= 100

    display_df[
        "avg_return"
    ] = display_df[
        "avg_return"
    ].round(4)

    display_df[
        "median_return"
    ] = display_df[
        "median_return"
    ].round(4)

    display_df[
        "win_rate"
    ] = display_df[
        "win_rate"
    ].round(2)

    display_df[
        "compound_return"
    ] = display_df[
        "compound_return"
    ].round(2)

    display_df[
        "max_drawdown"
    ] = display_df[
        "max_drawdown"
    ].round(2)

    display_df[
        "profit_factor"
    ] = display_df[
        "profit_factor"
    ].round(3)

    display_df[
        "sharpe"
    ] = display_df[
        "sharpe"
    ].round(3)

    display_df[
        "avg_holding"
    ] = display_df[
        "avg_holding"
    ].round(2)

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)

    print(
        display_df.to_string(
            index=False
        )
    )

    # ========================================================
    # EXIT REASON
    # ========================================================

    print()
    print("=" * 80)
    print("EXIT REASON")
    print("=" * 80)

    for max_holding in MAX_HOLDING_PERIODS:

        trades_df = all_trades[
            max_holding
        ]

        if trades_df.empty:
            continue

        print()
        print(
            f"Max holding = "
            f"{max_holding} days"
        )

        print(
            trades_df[
                "exit_reason"
            ]
            .value_counts()
            .to_string()
        )

    # ========================================================
    # BEST / WORST CONFIGURATION
    # ========================================================

    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
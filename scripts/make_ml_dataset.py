"""
Create a trade-level ML dataset from the actual pairs-trading strategy.

Each row represents one completed strategy trade.

Important:
- Entry threshold: +/- 1.5 z-score
- Exit threshold: +/- 0.5 z-score
- Lookback: 20 trading days
- Signals are executed one bar after the signal is observed.
- ML features are therefore taken from the signal day, not the execution day.
- Trade return includes 5 bps entry cost and 5 bps exit cost.
"""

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

DATA_PATH = Path("data/processed/ko_pep_daily.csv")
OUTPUT_PATH = Path("data/features/pairs_ml_dataset.csv")

LOOKBACK = 20
ENTRY_Z = 1.5
EXIT_Z = 0.5
HEDGE_RATIO = 1.0

FEE_RATE = 0.0005  # 5 basis points per entry/exit


# ============================================================
# LOAD DATA
# ============================================================

def load_prices() -> pd.DataFrame:
    """Load KO/PEP prices and normalize mixed timezone dates."""

    df = pd.read_csv(DATA_PATH)

    # Convert mixed timezone timestamps to one common timezone
    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
    )

    # Remove timezone information so the index is timezone-naive
    df["date"] = df["date"].dt.tz_localize(None)

    df = df.sort_values("date").set_index("date")

    required = {"asset_a", "asset_b"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain {required}. "
            f"Found: {list(df.columns)}"
        )

    df = df[["asset_a", "asset_b"]].dropna()

    return df

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    df = df.sort_values("date").set_index("date")

    required = {"asset_a", "asset_b"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain {required}. "
            f"Found: {list(df.columns)}"
        )

    df = df[["asset_a", "asset_b"]].dropna()

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create features using information available at the signal day.

    Because the strategy executes one bar after the signal,
    the features are shifted forward to the execution date.
    """

    result = signals.copy()

    # --------------------------------------------------------
    # Returns
    # --------------------------------------------------------

    asset_a_return_1d = prices["asset_a"].pct_change(1)
    asset_b_return_1d = prices["asset_b"].pct_change(1)

    asset_a_return_5d = prices["asset_a"].pct_change(5)
    asset_b_return_5d = prices["asset_b"].pct_change(5)

    # --------------------------------------------------------
    # Spread changes
    # --------------------------------------------------------

    spread_change_1d = result["spread"].diff(1)

    spread_volatility = (
        spread_change_1d
        .rolling(20)
        .std()
    )

    # --------------------------------------------------------
    # Z-score changes
    # --------------------------------------------------------

    z_score_change_1d = result["z_score"].diff(1)

    # --------------------------------------------------------
    # Pair return
    # --------------------------------------------------------

    pair_return_5d = (
        0.5 * (
            asset_a_return_5d
            - asset_b_return_5d
        )
    )

    # --------------------------------------------------------
    # Features available on signal day
    # --------------------------------------------------------

    signal_features = pd.DataFrame(index=result.index)

    signal_features["z_score"] = result["z_score"]
    signal_features["absolute_z_score"] = result["z_score"].abs()
    signal_features["z_score_change_1d"] = z_score_change_1d
    signal_features["spread_volatility"] = spread_volatility
    signal_features["spread_change_1d"] = spread_change_1d

    signal_features["asset_a_return_1d"] = asset_a_return_1d
    signal_features["asset_b_return_1d"] = asset_b_return_1d

    signal_features["asset_a_return_5d"] = asset_a_return_5d
    signal_features["asset_b_return_5d"] = asset_b_return_5d

    signal_features["pair_return_5d"] = pair_return_5d

    # --------------------------------------------------------
    # Shift features one day forward.
    #
    # Example:
    #
    # Signal observed on Jan 10
    # Trade executed on Jan 11
    #
    # Therefore Jan 11 ML row must use Jan 10 information.
    # --------------------------------------------------------

    execution_features = signal_features.shift(1)

    return execution_features


# ============================================================
# TRADE EXTRACTION
# ============================================================

def build_trade_dataset(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert the strategy's daily positions into completed trades.
    """

    position = signals["target_position"].copy()

    # --------------------------------------------------------
    # Daily asset returns
    # --------------------------------------------------------

    asset_a_return = prices["asset_a"].pct_change().fillna(0.0)
    asset_b_return = prices["asset_b"].pct_change().fillna(0.0)

    # Equal-weighted long/short pair return
    pair_daily_return = (
        0.5
        * (
            asset_a_return
            - asset_b_return
        )
    )

    # --------------------------------------------------------
    # Detect position changes
    # --------------------------------------------------------

    previous_position = position.shift(1).fillna(0.0)

    entries = []

    current_trade = None

    for i in range(len(position)):

        date = position.index[i]
        current_position = float(position.iloc[i])
        previous_pos = float(previous_position.iloc[i])

        # ----------------------------------------------------
        # No position
        # ----------------------------------------------------

        if current_trade is None:

            if current_position != 0:

                current_trade = {
                    "entry_date": date,
                    "position": current_position,
                }

            continue

        # ----------------------------------------------------
        # Existing trade continues
        # ----------------------------------------------------

        if current_position == current_trade["position"]:

            continue

        # ----------------------------------------------------
        # Existing trade closes
        #
        # This happens when:
        # 1. Position goes to zero
        # 2. Position reverses
        # ----------------------------------------------------

        exit_date = date

        entry_date = current_trade["entry_date"]
        trade_position = current_trade["position"]

        # Locate date positions
        entry_idx = position.index.get_loc(entry_date)
        exit_idx = position.index.get_loc(exit_date)

        # The old trade was exposed from entry date
        # until the day before the exit/reversal.
        exposure_dates = position.index[
            entry_idx:exit_idx
        ]

        exposure_positions = position.loc[
            exposure_dates
        ]

        # ----------------------------------------------------
        # Gross returns for this trade
        # ----------------------------------------------------

        trade_gross_returns = (
            trade_position
            * pair_daily_return.loc[exposure_dates]
        )

        gross_growth = (
            1.0 + trade_gross_returns
        ).prod()

        # ----------------------------------------------------
        # Apply entry + exit transaction costs
        # ----------------------------------------------------

        net_growth = (
            gross_growth
            * (1.0 - FEE_RATE)
            * (1.0 - FEE_RATE)
        )

        trade_return = net_growth - 1.0

        # ----------------------------------------------------
        # Feature snapshot
        #
        # Features are already aligned to execution date.
        # ----------------------------------------------------

        feature_row = features.loc[entry_date]

        trade = {
            "entry_date": entry_date,
            "exit_date": exit_date,
            "holding_bars": len(exposure_dates),
            "position": trade_position,

            "z_score": feature_row["z_score"],
            "absolute_z_score": feature_row["absolute_z_score"],
            "z_score_change_1d": feature_row["z_score_change_1d"],
            "spread_volatility": feature_row["spread_volatility"],
            "spread_change_1d": feature_row["spread_change_1d"],

            "asset_a_return_1d": feature_row["asset_a_return_1d"],
            "asset_b_return_1d": feature_row["asset_b_return_1d"],
            "asset_a_return_5d": feature_row["asset_a_return_5d"],
            "asset_b_return_5d": feature_row["asset_b_return_5d"],

            "pair_return_5d": feature_row["pair_return_5d"],

            "trade_return": trade_return,
            "good_trade": int(trade_return > 0),
        }

        entries.append(trade)

        # ----------------------------------------------------
        # If reversal, immediately start new trade.
        # ----------------------------------------------------

        if current_position != 0:

            current_trade = {
                "entry_date": date,
                "position": current_position,
            }

        else:

            current_trade = None

    # --------------------------------------------------------
    # Convert to DataFrame
    # --------------------------------------------------------

    trades = pd.DataFrame(entries)

    if trades.empty:
        raise ValueError(
            "No completed trades were found."
        )

    return trades


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("QUANTFORGE — TRADE-LEVEL ML DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # Load prices
    # --------------------------------------------------------

    prices = load_prices()

    print()
    print("Price data:")
    print(f"Rows: {len(prices)}")
    print(
        f"Period: "
        f"{prices.index.min().date()} -> "
        f"{prices.index.max().date()}"
    )

    # --------------------------------------------------------
    # Strategy
    # --------------------------------------------------------

    config = PairsTradingConfig(
        lookback=LOOKBACK,
        entry_z=ENTRY_Z,
        exit_z=EXIT_Z,
        hedge_ratio=HEDGE_RATIO,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    features = create_features(
        prices,
        signals,
    )

    # --------------------------------------------------------
    # Trades
    # --------------------------------------------------------

    trades = build_trade_dataset(
        prices,
        signals,
        features,
    )

    # --------------------------------------------------------
    # Remove rows with missing features
    # --------------------------------------------------------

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
    ]

    before = len(trades)

    trades = trades.dropna(
        subset=feature_columns
    ).reset_index(drop=True)

    removed = before - len(trades)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    trades.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRADE DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Completed trades: {len(trades)}"
    )

    print(
        f"Rows removed because of missing features: {removed}"
    )

    print(
        f"Long trades: "
        f"{(trades['position'] == 1).sum()}"
    )

    print(
        f"Short trades: "
        f"{(trades['position'] == -1).sum()}"
    )

    print()

    print(
        f"Winning trades: "
        f"{trades['good_trade'].sum()}"
    )

    print(
        f"Losing trades: "
        f"{(trades['good_trade'] == 0).sum()}"
    )

    print(
        f"Win rate: "
        f"{trades['good_trade'].mean() * 100:.2f}%"
    )

    print()

    print(
        f"Average trade return: "
        f"{trades['trade_return'].mean() * 100:.4f}%"
    )

    print(
        f"Median trade return: "
        f"{trades['trade_return'].median() * 100:.4f}%"
    )

    print(
        f"Best trade: "
        f"{trades['trade_return'].max() * 100:.4f}%"
    )

    print(
        f"Worst trade: "
        f"{trades['trade_return'].min() * 100:.4f}%"
    )

    print()

    print(
        f"Average holding period: "
        f"{trades['holding_bars'].mean():.2f} bars"
    )

    print(
        f"Median holding period: "
        f"{trades['holding_bars'].median():.0f} bars"
    )

    print()

    print("Return by position:")

    print(
        trades
        .groupby("position")["trade_return"]
        .agg(
            ["count", "mean", "median"]
        )
        .assign(
            mean=lambda x: x["mean"] * 100,
            median=lambda x: x["median"] * 100,
        )
    )

    print()

    print("First 10 trades:")

    print(
        trades[
            [
                "entry_date",
                "exit_date",
                "holding_bars",
                "position",
                "z_score",
                "trade_return",
                "good_trade",
            ]
        ].head(10).to_string(index=False)
    )

    print()

    print("=" * 70)
    print("DATASET SAVED")
    print("=" * 70)

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
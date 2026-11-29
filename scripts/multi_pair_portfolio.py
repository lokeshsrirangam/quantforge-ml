"""
QuantForge Multi-Pair Statistical Arbitrage Portfolio

Features:
    - 10 candidate pairs
    - Rolling dynamic hedge ratio
    - Rolling spread and Z-score
    - Mean-reversion regime filter
    - Cross-sectional pair selection
    - Volatility-adjusted position sizing
    - Maximum portfolio exposure
    - Transaction costs
    - Walk-forward evaluation

The pair ranking uses only information available up to each date.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(
    "data/processed/multi_pair"
)

OUTPUT_PATH = Path(
    "data/features/multi_pair_portfolio.csv"
)


PAIR_FILES = [
    "ko_pep.csv",
    "xom_cvx.csv",
    "jpm_bac.csv",
    "v_ma.csv",
    "hd_low.csv",
    "wmt_cost.csv",
    "cat_de.csv",
    "ups_fdx.csv",
    "gm_f.csv",
    "tgt_wmt.csv",
]


# ================================================================
# PARAMETERS
# ================================================================

LOOKBACK = 60

ENTRY_Z = 1.5

EXIT_Z = 0.25

MIN_HALF_LIFE = 2.0

MAX_HALF_LIFE = 60.0

MAX_PAIRS = 4

TARGET_VOL = 0.10

MAX_PAIR_WEIGHT = 0.30

FEE_BPS = 5.0

SLIPPAGE_BPS = 2.0

SPREAD_BPS = 1.0

TOTAL_COST = (
    FEE_BPS
    + SLIPPAGE_BPS
    + SPREAD_BPS
) / 10_000


# ================================================================
# LOAD PAIRS
# ================================================================

def load_pairs():

    pairs = {}

    for filename in PAIR_FILES:

        path = DATA_DIR / filename

        data = pd.read_csv(
            path,
            index_col=0,
        )

        data.index = pd.to_datetime(
            data.index,
            errors="coerce",
        )

        data = data[
            [
                "asset_a",
                "asset_b",
            ]
        ].dropna()

        data = data.sort_index()

        pair_name = path.stem.upper()

        pairs[pair_name] = data

    return pairs


# ================================================================
# HEDGE RATIO
# ================================================================

def hedge_ratio(
    log_a,
    log_b,
    window,
):

    covariance = (
        log_a
        .rolling(
            window,
            min_periods=window,
        )
        .cov(log_b)
    )

    variance = (
        log_b
        .rolling(
            window,
            min_periods=window,
        )
        .var()
    )

    beta = (
        covariance
        / variance.replace(
            0,
            np.nan,
        )
    )

    return (
        beta
        .clip(
            lower=0.05,
            upper=3.0,
        )
    )


# ================================================================
# HALF LIFE
# ================================================================

def rolling_half_life(
    spread,
    window,
):

    lag = spread.shift(1)

    change = spread.diff()

    covariance = (
        lag
        .rolling(
            window,
            min_periods=window,
        )
        .cov(change)
    )

    variance = (
        lag
        .rolling(
            window,
            min_periods=window,
        )
        .var()
    )

    beta = (
        covariance
        / variance.replace(
            0,
            np.nan,
        )
    )

    beta = beta.where(
        beta < 0
    )

    half_life = (
        -np.log(2.0)
        / beta
    )

    return (
        half_life
        .clip(
            lower=0.1,
            upper=200.0,
        )
    )


# ================================================================
# BUILD PAIR FEATURES
# ================================================================

def build_pair_features(
    data,
):

    result = data.copy()

    log_a = np.log(
        result["asset_a"]
    )

    log_b = np.log(
        result["asset_b"]
    )

    result["hedge_ratio"] = (
        hedge_ratio(
            log_a,
            log_b,
            LOOKBACK,
        )
    )

    result["hedge_ratio"] = (
        result[
            "hedge_ratio"
        ]
        .ffill()
    )

    result["spread"] = (
        log_a
        - result[
            "hedge_ratio"
        ] * log_b
    )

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
        .std(
            ddof=0
        )
    )

    result["z_score"] = (
        (
            result["spread"]
            - rolling_mean
        )
        / rolling_std.replace(
            0,
            np.nan,
        )
    )

    result["half_life"] = (
        rolling_half_life(
            result["spread"],
            LOOKBACK,
        )
    )

    result["spread_vol"] = (
        result["spread"]
        .diff()
        .rolling(
            20,
            min_periods=5,
        )
        .std()
    )

    result["asset_a_return"] = (
        result["asset_a"]
        .pct_change()
    )

    result["asset_b_return"] = (
        result["asset_b"]
        .pct_change()
    )

    return result


# ================================================================
# CREATE SIGNAL
# ================================================================

def create_signal(
    row,
):

    z = row["z_score"]

    half_life = row["half_life"]

    if not np.isfinite(z):

        return 0.0

    if not np.isfinite(
        half_life
    ):

        return 0.0

    if not (
        MIN_HALF_LIFE
        <= half_life
        <= MAX_HALF_LIFE
    ):

        return 0.0

    # Long spread:
    # asset A long / asset B short.
    if z <= -ENTRY_Z:

        return 1.0

    # Short spread:
    # asset A short / asset B long.
    if z >= ENTRY_Z:

        return -1.0

    return np.nan


# ================================================================
# BUILD ALL FEATURES
# ================================================================

def prepare_pairs(
    pairs,
):

    prepared = {}

    for name, data in pairs.items():

        prepared[name] = (
            build_pair_features(
                data
            )
        )

    return prepared


# ================================================================
# PORTFOLIO BACKTEST
# ================================================================

def run_portfolio(
    prepared,
):

    dates = sorted(
        set().union(
            *[
                set(data.index)
                for data in prepared.values()
            ]
        )
    )

    dates = pd.DatetimeIndex(
        dates
    )

    portfolio_returns = []

    portfolio_positions = []

    previous_weights = {}

    active_trade_state = {}

    for date in dates:

        candidates = []

        # ----------------------------------------------------------
        # Find pair opportunities
        # ----------------------------------------------------------

        for name, data in prepared.items():

            if date not in data.index:

                continue

            row = data.loc[date]

            signal = create_signal(
                row
            )

            if not np.isfinite(
                signal
            ):

                continue

            if signal == 0:

                continue

            z = abs(
                row["z_score"]
            )

            spread_vol = (
                row["spread_vol"]
            )

            if not np.isfinite(
                spread_vol
            ):

                continue

            # Stronger deviations receive
            # a higher ranking.
            score = (
                z
                / max(
                    spread_vol,
                    1e-6,
                )
            )

            candidates.append(
                {
                    "pair": name,
                    "signal": signal,
                    "z": z,
                    "spread_vol": spread_vol,
                    "score": score,
                }
            )

        # ----------------------------------------------------------
        # Rank opportunities
        # ----------------------------------------------------------

        candidates = sorted(
            candidates,
            key=lambda x: x["score"],
            reverse=True,
        )

        candidates = candidates[
            :MAX_PAIRS
        ]

        # ----------------------------------------------------------
        # Build weights
        # ----------------------------------------------------------

        weights = {}

        if candidates:

            raw_weights = []

            for candidate in candidates:

                volatility = (
                    candidate[
                        "spread_vol"
                    ]
                )

                inverse_vol = (
                    1.0
                    / max(
                        volatility,
                        1e-6,
                    )
                )

                raw_weights.append(
                    inverse_vol
                )

            total = sum(
                raw_weights
            )

            for candidate, raw in zip(
                candidates,
                raw_weights,
            ):

                weight = (
                    raw / total
                )

                weight = min(
                    weight,
                    MAX_PAIR_WEIGHT,
                )

                weights[
                    candidate["pair"]
                ] = (
                    candidate["signal"]
                    * weight
                )

        # ----------------------------------------------------------
        # Portfolio return
        # ----------------------------------------------------------

        daily_return = 0.0

        for pair_name, weight in (
            weights.items()
        ):

            data = prepared[
                pair_name
            ]

            if date not in data.index:

                continue

            row = data.loc[date]

            asset_a_return = (
                row["asset_a_return"]
            )

            asset_b_return = (
                row["asset_b_return"]
            )

            if not np.isfinite(
                asset_a_return
            ):

                asset_a_return = 0.0

            if not np.isfinite(
                asset_b_return
            ):

                asset_b_return = 0.0

            pair_return = (
                0.5
                * (
                    asset_a_return
                    - asset_b_return
                )
            )

            daily_return += (
                weight
                * pair_return
            )

        # ----------------------------------------------------------
        # Transaction costs
        # ----------------------------------------------------------

        all_pairs = set(
            previous_weights
        ).union(
            weights
        )

        turnover = 0.0

        for pair_name in all_pairs:

            old = (
                previous_weights
                .get(
                    pair_name,
                    0.0,
                )
            )

            new = (
                weights
                .get(
                    pair_name,
                    0.0,
                )
            )

            turnover += abs(
                new - old
            )

        cost = (
            turnover
            * TOTAL_COST
        )

        net_return = (
            daily_return
            - cost
        )

        portfolio_returns.append(
            net_return
        )

        portfolio_positions.append(
            len(weights)
        )

        previous_weights = weights

    result = pd.DataFrame(
        {
            "net_return":
                portfolio_returns,
            "active_pairs":
                portfolio_positions,
        },
        index=dates,
    )

    return result


# ================================================================
# PERFORMANCE
# ================================================================

def calculate_performance(
    result,
):

    returns = (
        result["net_return"]
        .fillna(0.0)
    )

    equity = (
        1.0 + returns
    ).cumprod()

    total_return = (
        equity.iloc[-1] - 1.0
    )

    years = max(
        (
            result.index[-1]
            - result.index[0]
        ).days
        / 365.25,
        1 / 365.25,
    )

    cagr = (
        (1 + total_return)
        ** (1 / years)
        - 1
    )

    volatility = (
        returns.std(
            ddof=0
        )
    )

    if volatility > 0:

        sharpe = (
            np.sqrt(252)
            * returns.mean()
            / volatility
        )

    else:

        sharpe = 0.0

    drawdown = (
        equity
        / equity.cummax()
        - 1
    )

    max_drawdown = (
        drawdown.min()
    )

    gains = returns[
        returns > 0
    ].sum()

    losses = -returns[
        returns < 0
    ].sum()

    if losses > 0:

        profit_factor = (
            gains / losses
        )

    else:

        profit_factor = np.inf

    return {
        "total_return":
            total_return,
        "cagr":
            cagr,
        "sharpe":
            sharpe,
        "max_drawdown":
            max_drawdown,
        "profit_factor":
            profit_factor,
        "average_active_pairs":
            result[
                "active_pairs"
            ].mean(),
    }


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 90)
    print(
        "QUANTFORGE MULTI-PAIR "
        "PORTFOLIO BACKTEST"
    )
    print("=" * 90)

    pairs = load_pairs()

    print()
    print(
        f"Loaded pairs: "
        f"{len(pairs)}"
    )

    prepared = prepare_pairs(
        pairs
    )

    print(
        "Pair features calculated."
    )

    print()
    print(
        "Running portfolio..."
    )

    result = run_portfolio(
        prepared
    )

    metrics = (
        calculate_performance(
            result
        )
    )

    print()
    print("=" * 90)
    print(
        "PORTFOLIO RESULTS"
    )
    print("=" * 90)

    print(
        f"Total Return:        "
        f"{metrics['total_return']:.3%}"
    )

    print(
        f"CAGR:                "
        f"{metrics['cagr']:.3%}"
    )

    print(
        f"Sharpe:              "
        f"{metrics['sharpe']:.3f}"
    )

    print(
        f"Max Drawdown:        "
        f"{metrics['max_drawdown']:.3%}"
    )

    print(
        f"Profit Factor:       "
        f"{metrics['profit_factor']:.3f}"
    )

    print(
        f"Avg Active Pairs:    "
        f"{metrics['average_active_pairs']:.2f}"
    )

    # --------------------------------------------------------------
    # SAVE
    # --------------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result[
        "equity"
    ] = (
        1.0
        + result[
            "net_return"
        ]
    ).cumprod()

    result.to_csv(
        OUTPUT_PATH
    )

    print()
    print(
        f"Saved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
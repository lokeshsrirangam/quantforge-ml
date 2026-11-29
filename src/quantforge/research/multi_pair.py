"""
QuantForge Walk-Forward Multi-Pair Portfolio

Training:
    Select pairs using ONLY historical training data.

Testing:
    Evaluate selected pairs on the following unseen year.

Windows:
    Train 2020-2022 -> Test 2023
    Train 2020-2023 -> Test 2024

No full-sample pair selection.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Data files are deployed with the project root, while the Python package may
# be imported from site-packages on hosts such as Render.
PROJECT_ROOT = Path.cwd().resolve()
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "multi_pair"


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


# ============================================================
# STRATEGY PARAMETERS
# ============================================================

LOOKBACK = 60

ENTRY_Z = 1.5

EXIT_Z = 0.25

MIN_HALF_LIFE = 2.0

MAX_HALF_LIFE = 60.0

COST_BPS = 8.0

COST = COST_BPS / 10_000

MAX_PAIRS = 4

MIN_TRAIN_TRADES = 8


# ============================================================
# LOAD DATA
# ============================================================

def load_pairs():

    pairs = {}

    for filename in PAIR_FILES:

        path = DATA_DIR / filename

        df = pd.read_csv(
            path,
            index_col=0
        )

        df.index = pd.to_datetime(
            df.index
        )

        df = df[
            [
                "asset_a",
                "asset_b"
            ]
        ].dropna()

        df = df.sort_index()

        pairs[path.stem.upper()] = df

    return pairs


# ============================================================
# FEATURES
# ============================================================

def calculate_features(df):

    result = df.copy()

    log_a = np.log(
        result["asset_a"]
    )

    log_b = np.log(
        result["asset_b"]
    )

    covariance = (
        log_a
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .cov(log_b)
    )

    variance = (
        log_b
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .var()
    )

    beta = (
        covariance
        / variance.replace(
            0,
            np.nan
        )
    )

    beta = (
        beta
        .clip(
            0.05,
            3.0
        )
        .ffill()
        .fillna(1.0)
    )

    result["hedge_ratio"] = beta

    result["spread"] = (
        log_a
        - beta * log_b
    )

    mean = (
        result["spread"]
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .mean()
    )

    std = (
        result["spread"]
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .std(
            ddof=0
        )
    )

    result["z"] = (
        (
            result["spread"]
            - mean
        )
        / std.replace(
            0,
            np.nan
        )
    )

    lag = result["spread"].shift(1)

    change = result["spread"].diff()

    covariance_hl = (
        lag
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .cov(change)
    )

    variance_hl = (
        lag
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK
        )
        .var()
    )

    beta_hl = (
        covariance_hl
        / variance_hl.replace(
            0,
            np.nan
        )
    )

    beta_hl = beta_hl.where(
        beta_hl < 0
    )

    result["half_life"] = (
        -np.log(2)
        / beta_hl
    ).clip(
        0.1,
        200
    )

    result["a_return"] = (
        result["asset_a"]
        .pct_change()
        .fillna(0)
    )

    result["b_return"] = (
        result["asset_b"]
        .pct_change()
        .fillna(0)
    )

    return result


# ============================================================
# SINGLE PAIR BACKTEST
# ============================================================

def backtest_pair(
    df,
    start=None,
    end=None
):

    if start is not None:

        df = df[
            df.index >= start
        ]

    if end is not None:

        df = df[
            df.index <= end
        ]

    if len(df) < LOOKBACK + 10:

        return None

    z = df["z"]

    half_life = df[
        "half_life"
    ]

    allowed = half_life.between(
        MIN_HALF_LIFE,
        MAX_HALF_LIFE
    )

    target = pd.Series(
        np.nan,
        index=df.index
    )

    target.loc[
        (z <= -ENTRY_Z)
        & allowed
    ] = 1.0

    target.loc[
        (z >= ENTRY_Z)
        & allowed
    ] = -1.0

    target.loc[
        z.abs() <= EXIT_Z
    ] = 0.0

    target = (
        target
        .ffill()
        .fillna(0)
    )

    position = (
        target
        .shift(1)
        .fillna(0)
    )

    gross = (
        position
        * 0.5
        * (
            df["a_return"]
            - df["b_return"]
        )
    )

    turnover = (
        position
        .diff()
        .abs()
        .fillna(
            position.abs()
        )
    )

    cost = (
        turnover * COST
    )

    net = (
        gross - cost
    )

    equity = (
        1 + net
    ).cumprod()

    trades = int(
        position.diff()
        .abs()
        .gt(0)
        .sum()
    )

    volatility = net.std()

    sharpe = (
        np.sqrt(252)
        * net.mean()
        / volatility
        if volatility > 0
        else 0
    )

    total_return = (
        equity.iloc[-1] - 1
    )

    drawdown = (
        equity
        / equity.cummax()
        - 1
    )

    max_dd = drawdown.min()

    gains = net[
        net > 0
    ].sum()

    losses = -net[
        net < 0
    ].sum()

    profit_factor = (
        gains / losses
        if losses > 0
        else np.inf
    )

    return {
        "net": net,
        "equity": equity,
        "trades": trades,
        "sharpe": sharpe,
        "return": total_return,
        "max_dd": max_dd,
        "profit_factor": profit_factor,
    }


# ============================================================
# PAIR SELECTION
# ============================================================

def select_pairs(
    prepared,
    train_start,
    train_end
):

    candidates = []

    for name, df in prepared.items():

        train = df[
            (df.index >= train_start)
            & (df.index <= train_end)
        ]

        result = backtest_pair(
            train
        )

        if result is None:

            continue

        if result["trades"] < MIN_TRAIN_TRADES:

            continue

        # ----------------------------------------------------
        # Score uses ONLY training information.
        #
        # Higher Sharpe is better.
        # Higher profit factor is better.
        # Smaller drawdown is better.
        # ----------------------------------------------------

        score = (
            result["sharpe"]
            + 0.50
            * (
                result["profit_factor"]
                - 1
            )
            + 0.25
            * result["max_dd"]
        )

        candidates.append(
            {
                "pair": name,
                "score": score,
                "train_sharpe":
                    result["sharpe"],
                "train_return":
                    result["return"],
                "train_dd":
                    result["max_dd"],
                "train_pf":
                    result["profit_factor"],
                "train_trades":
                    result["trades"],
            }
        )

    ranking = pd.DataFrame(
        candidates
    )

    if ranking.empty:

        return ranking

    ranking = ranking.sort_values(
        "score",
        ascending=False
    )

    return ranking.head(
        MAX_PAIRS
    )


# ============================================================
# PORTFOLIO
# ============================================================

def run_portfolio(
    prepared,
    selected,
    test_start,
    test_end
):

    if selected.empty:

        return None

    pair_results = {}

    for pair in selected["pair"]:

        df = prepared[pair]

        # ----------------------------------------------------
        # Important:
        # Features were calculated using historical data.
        # The test begins only after the training period.
        # ----------------------------------------------------

        test = df[
            (df.index >= test_start)
            & (df.index <= test_end)
        ]

        result = backtest_pair(
            test
        )

        if result is not None:

            pair_results[pair] = result

    if not pair_results:

        return None

    all_dates = sorted(
        set().union(
            *[
                set(r["net"].index)
                for r in pair_results.values()
            ]
        )
    )

    all_dates = pd.DatetimeIndex(
        all_dates
    )

    # Equal allocation among selected pairs.
    weight = (
        1.0
        / len(pair_results)
    )

    portfolio = pd.Series(
        0.0,
        index=all_dates
    )

    for pair, result in pair_results.items():

        series = (
            result["net"]
            .reindex(
                all_dates
            )
            .fillna(0)
        )

        portfolio += (
            weight * series
        )

    equity = (
        1 + portfolio
    ).cumprod()

    total_return = (
        equity.iloc[-1] - 1
    )

    years = max(
        len(portfolio) / 252,
        1 / 252
    )

    cagr = (
        (1 + total_return)
        ** (1 / years)
        - 1
    )

    volatility = portfolio.std()

    sharpe = (
        np.sqrt(252)
        * portfolio.mean()
        / volatility
        if volatility > 0
        else 0
    )

    drawdown = (
        equity
        / equity.cummax()
        - 1
    )

    max_dd = drawdown.min()

    gains = portfolio[
        portfolio > 0
    ].sum()

    losses = -portfolio[
        portfolio < 0
    ].sum()

    pf = (
        gains / losses
        if losses > 0
        else np.inf
    )

    trades = sum(
        r["trades"]
        for r in pair_results.values()
    )

    return {
        "net": portfolio,
        "equity": equity,
        "return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "profit_factor": pf,
        "trades": trades,
    }


# ============================================================
# MAIN WALK-FORWARD
# ============================================================

def main():

    print("=" * 100)
    print(
        "QUANTFORGE WALK-FORWARD "
        "MULTI-PAIR PORTFOLIO"
    )
    print("=" * 100)

    pairs = load_pairs()

    print(
        f"\nLoaded {len(pairs)} pairs."
    )

    prepared = {}

    for name, df in pairs.items():

        prepared[name] = (
            calculate_features(df)
        )

    # ========================================================
    # WALK 1
    # ========================================================

    print("\n")
    print("=" * 100)
    print(
        "WALK 1: TRAIN 2020-2022 "
        "-> TEST 2023"
    )
    print("=" * 100)

    selected_2023 = select_pairs(
        prepared,
        "2020-01-01",
        "2022-12-31"
    )

    print("\nSelected pairs:")

    if selected_2023.empty:

        print("NONE")

    else:

        print(
            selected_2023.to_string(
                index=False
            )
        )

    result_2023 = run_portfolio(
        prepared,
        selected_2023,
        "2023-01-01",
        "2023-12-31"
    )

    if result_2023 is not None:

        print("\n2023 OUT-OF-SAMPLE:")

        print(
            f"Return:        "
            f"{result_2023['return']:.2%}"
        )

        print(
            f"CAGR:          "
            f"{result_2023['cagr']:.2%}"
        )

        print(
            f"Sharpe:        "
            f"{result_2023['sharpe']:.3f}"
        )

        print(
            f"Max Drawdown:  "
            f"{result_2023['max_dd']:.2%}"
        )

        print(
            f"Profit Factor: "
            f"{result_2023['profit_factor']:.3f}"
        )

        print(
            f"Trades:        "
            f"{result_2023['trades']}"
        )

    # ========================================================
    # WALK 2
    # ========================================================

    print("\n")
    print("=" * 100)
    print(
        "WALK 2: TRAIN 2020-2023 "
        "-> TEST 2024"
    )
    print("=" * 100)

    selected_2024 = select_pairs(
        prepared,
        "2020-01-01",
        "2023-12-31"
    )

    print("\nSelected pairs:")

    if selected_2024.empty:

        print("NONE")

    else:

        print(
            selected_2024.to_string(
                index=False
            )
        )

    result_2024 = run_portfolio(
        prepared,
        selected_2024,
        "2024-01-01",
        "2024-12-31"
    )

    if result_2024 is not None:

        print("\n2024 OUT-OF-SAMPLE:")

        print(
            f"Return:        "
            f"{result_2024['return']:.2%}"
        )

        print(
            f"CAGR:          "
            f"{result_2024['cagr']:.2%}"
        )

        print(
            f"Sharpe:        "
            f"{result_2024['sharpe']:.3f}"
        )

        print(
            f"Max Drawdown:  "
            f"{result_2024['max_dd']:.2%}"
        )

        print(
            f"Profit Factor: "
            f"{result_2024['profit_factor']:.3f}"
        )

        print(
            f"Trades:        "
            f"{result_2024['trades']}"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n")
    print("=" * 100)
    print(
        "WALK-FORWARD SUMMARY"
    )
    print("=" * 100)

    if (
        result_2023 is not None
        and result_2024 is not None
    ):

        combined = pd.concat(
            [
                result_2023["net"],
                result_2024["net"],
            ]
        ).sort_index()

        equity = (
            1 + combined
        ).cumprod()

        total_return = (
            equity.iloc[-1] - 1
        )

        years = (
            len(combined) / 252
        )

        cagr = (
            (1 + total_return)
            ** (1 / years)
            - 1
        )

        volatility = combined.std()

        sharpe = (
            np.sqrt(252)
            * combined.mean()
            / volatility
            if volatility > 0
            else 0
        )

        drawdown = (
            equity
            / equity.cummax()
            - 1
        )

        max_dd = drawdown.min()

        gains = combined[
            combined > 0
        ].sum()

        losses = -combined[
            combined < 0
        ].sum()

        pf = (
            gains / losses
            if losses > 0
            else np.inf
        )

        print(
            f"Combined OOS Return: "
            f"{total_return:.2%}"
        )

        print(
            f"Combined OOS CAGR:   "
            f"{cagr:.2%}"
        )

        print(
            f"Combined OOS Sharpe: "
            f"{sharpe:.3f}"
        )

        print(
            f"Worst OOS Drawdown:   "
            f"{max_dd:.2%}"
        )

        print(
            f"Combined OOS PF:      "
            f"{pf:.3f}"
        )

        positive_years = sum(
            value > 0
            for value in (
                result_2023["return"],
                result_2024["return"],
            )
        )
        print(f"\nPositive OOS years: {positive_years}/2")


if __name__ == "__main__":
    main()

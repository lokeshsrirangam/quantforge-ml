"""
QuantForge Fast Risk-Adjusted Walk-Forward Optimizer

Goal:
    Improve:
        - CAGR
        - Sharpe ratio
        - Profit factor

    While controlling:
        - Maximum drawdown
        - Trade frequency
        - Overfitting

Method:
    3-year training window
        ->
    select parameters
        ->
    next-year untouched OOS test

This is a research optimizer, not a guarantee of future performance.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


# ================================================================
# FILES
# ================================================================

DATA_PATH = Path(
    "data/processed/ko_pep_daily.csv"
)

OUTPUT_PATH = Path(
    "data/features/risk_adjusted_walk_forward_v3.csv"
)


# ================================================================
# COSTS
# ================================================================

FEE_BPS = 5.0
SLIPPAGE_BPS = 2.0
HALF_SPREAD_BPS = 1.0


# ================================================================
# SEARCH SPACE
#
# Kept intentionally small so it runs quickly.
# ================================================================

LOOKBACKS = [
    40,
    60,
    80,
]

ENTRY_ZS = [
    1.50,
    1.75,
    2.00,
]

EXIT_ZS = [
    0.00,
    0.25,
    0.50,
]

MAX_HALF_LIVES = [
    20.0,
    30.0,
    45.0,
]

MAX_HOLDING_PERIODS = [
    5,
    10,
    15,
]

STOP_ZS = [
    2.5,
    3.0,
]

VOL_TARGETS = [
    0.075,
    0.10,
]


# ================================================================
# WALK-FORWARD
# ================================================================

TRAIN_YEARS = 3

# Actual entries, not daily position changes.
MIN_TRAIN_ENTRIES = 8


# ================================================================
# LOAD DATA
# ================================================================

def load_prices() -> pd.DataFrame:

    prices = pd.read_csv(
        DATA_PATH,
        index_col=0,
    )

    # Handles mixed timezone timestamps.
    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce",
        utc=True,
    )

    prices = prices.loc[
        prices.index.notna()
    ]

    # Convert to US market time and remove timezone.
    prices.index = (
        prices.index
        .tz_convert("America/New_York")
        .tz_localize(None)
    )

    prices = prices[
        [
            "asset_a",
            "asset_b",
        ]
    ].dropna()

    prices = prices.sort_index()

    prices = prices[
        ~prices.index.duplicated(
            keep="first"
        )
    ]

    return prices


# ================================================================
# ACTUAL TRADE COUNT
# ================================================================

def count_entries(position) -> int:

    position = np.asarray(
        position,
        dtype=float,
    )

    active = (
        np.abs(position) > 1e-12
    )

    previous = np.concatenate(
        [
            np.array([False]),
            active[:-1],
        ]
    )

    entries = (
        active
        & ~previous
    )

    return int(
        entries.sum()
    )


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(
    result: pd.DataFrame,
) -> dict:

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

    days = max(
        (
            result.index[-1]
            - result.index[0]
        ).days,
        1,
    )

    years = max(
        days / 365.25,
        1.0 / 365.25,
    )

    if total_return > -1.0:

        cagr = (
            (1.0 + total_return)
            ** (1.0 / years)
            - 1.0
        )

    else:

        cagr = -1.0

    volatility = returns.std(
        ddof=0
    )

    if volatility > 0:

        sharpe = (
            np.sqrt(252.0)
            * returns.mean()
            / volatility
        )

    else:

        sharpe = 0.0

    drawdown = (
        equity
        / equity.cummax()
        - 1.0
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

    elif gains > 0:

        profit_factor = np.inf

    else:

        profit_factor = 0.0

    # IMPORTANT:
    # Count actual entries, not daily volatility-sizing changes.
    entries = count_entries(
        result["position"]
    )

    return {
        "return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "entries": entries,
    }


# ================================================================
# OBJECTIVE
# ================================================================

def objective(
    metrics: dict,
) -> float:

    entries = metrics["entries"]

    # Reject extremely sparse strategies.
    if entries < MIN_TRAIN_ENTRIES:

        return -999.0

    cagr = metrics["cagr"]

    sharpe = metrics["sharpe"]

    drawdown = abs(
        metrics["max_drawdown"]
    )

    profit_factor = min(
        metrics["profit_factor"],
        3.0,
    )

    # Risk-adjusted objective.
    score = (
        2.5 * cagr
        + 0.75 * sharpe
        + 0.15 * (
            profit_factor - 1.0
        )
        - 1.0 * drawdown
    )

    return score


# ================================================================
# RISK CONTROLS
# ================================================================

def apply_risk_controls(
    signals: pd.DataFrame,
    max_holding: int,
    stop_z: float,
    vol_target: float,
) -> pd.DataFrame:

    result = signals.copy()

    raw_position = (
        result[
            "target_position"
        ]
        .fillna(0.0)
        .to_numpy(
            dtype=float
        )
    )

    z_score = (
        result[
            "z_score"
        ]
        .fillna(0.0)
        .to_numpy(
            dtype=float
        )
    )

    spread = (
        result[
            "spread"
        ]
        .to_numpy(
            dtype=float
        )
    )

    n = len(result)

    position = np.zeros(
        n,
        dtype=float,
    )

    holding = 0

    previous = 0.0

    for i in range(n):

        desired = raw_position[i]

        z = z_score[i]

        # New trade.
        if (
            desired != 0.0
            and previous == 0.0
        ):

            holding = 1

        # Existing trade.
        elif (
            desired != 0.0
            and previous != 0.0
        ):

            holding += 1

        # Flat.
        else:

            holding = 0

        current = desired

        # --------------------------------------------------------
        # Z-SCORE STOP
        # --------------------------------------------------------

        if (
            current != 0.0
            and abs(z) >= stop_z
        ):

            current = 0.0
            holding = 0

        # --------------------------------------------------------
        # TIME STOP
        # --------------------------------------------------------

        if (
            current != 0.0
            and holding > max_holding
        ):

            current = 0.0
            holding = 0

        position[i] = current

        previous = current

    # ------------------------------------------------------------
    # VOLATILITY TARGETING
    # ------------------------------------------------------------

    spread_change = np.diff(
        spread,
        prepend=spread[0],
    )

    rolling_vol = (
        pd.Series(
            spread_change,
            index=result.index,
        )
        .rolling(
            20,
            min_periods=5,
        )
        .std()
        .to_numpy()
    )

    annualized_vol = (
        rolling_vol
        * np.sqrt(252.0)
    )

    multiplier = np.divide(
        vol_target,
        annualized_vol,
        out=np.ones(n),
        where=(
            annualized_vol > 1e-12
        ),
    )

    multiplier = np.clip(
        multiplier,
        0.25,
        1.0,
    )

    result[
        "target_position"
    ] = (
        position
        * multiplier
    )

    return result


# ================================================================
# EVALUATE ONE RISK CONFIGURATION
# ================================================================

def evaluate_risk_config(
    signals: pd.DataFrame,
    max_holding: int,
    stop_z: float,
    vol_target: float,
) -> dict:

    controlled = apply_risk_controls(
        signals,
        max_holding=max_holding,
        stop_z=stop_z,
        vol_target=vol_target,
    )

    backtest = run_pairs_backtest(
        controlled,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        half_spread_bps=HALF_SPREAD_BPS,
    )

    metrics = calculate_metrics(
        backtest
    )

    metrics.update(
        {
            "max_holding": max_holding,
            "stop_z": stop_z,
            "vol_target": vol_target,
        }
    )

    metrics["score"] = objective(
        metrics
    )

    return metrics


# ================================================================
# OPTIMIZE TRAINING WINDOW
# ================================================================

def optimize_training(
    prices: pd.DataFrame,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
) -> dict:

    train = prices.loc[
        (
            prices.index
            >= train_start
        )
        & (
            prices.index
            < train_end
        )
    ].copy()

    if len(train) < 100:

        raise RuntimeError(
            "Insufficient training data."
        )

    best = None

    base_configs = 0
    risk_configs = 0

    # ------------------------------------------------------------
    # BUILD BASE STRATEGIES
    # ------------------------------------------------------------

    for lookback in LOOKBACKS:

        for entry_z in ENTRY_ZS:

            for exit_z in EXIT_ZS:

                if entry_z <= exit_z:

                    continue

                for max_half_life in (
                    MAX_HALF_LIVES
                ):

                    base_configs += 1

                    config = (
                        PairsTradingConfig(
                            lookback=lookback,
                            entry_z=entry_z,
                            exit_z=exit_z,
                            min_half_life=1.0,
                            max_half_life=max_half_life,
                        )
                    )

                    try:

                        signals = (
                            create_pairs_signals(
                                train,
                                config,
                            )
                        )

                    except Exception:

                        continue

                    # ------------------------------------------------
                    # RISK SEARCH
                    # ------------------------------------------------

                    for max_holding in (
                        MAX_HOLDING_PERIODS
                    ):

                        for stop_z in STOP_ZS:

                            for vol_target in (
                                VOL_TARGETS
                            ):

                                risk_configs += 1

                                try:

                                    metrics = (
                                        evaluate_risk_config(
                                            signals,
                                            max_holding,
                                            stop_z,
                                            vol_target,
                                        )
                                    )

                                except Exception:

                                    continue

                                if (
                                    best is None
                                    or metrics[
                                        "score"
                                    ]
                                    > best[
                                        "score"
                                    ]
                                ):

                                    best = {
                                        **metrics,

                                        "lookback": (
                                            lookback
                                        ),

                                        "entry_z": (
                                            entry_z
                                        ),

                                        "exit_z": (
                                            exit_z
                                        ),

                                        "max_half_life": (
                                            max_half_life
                                        ),
                                    }

    print(
        f"Base configurations: "
        f"{base_configs}"
    )

    print(
        f"Risk configurations: "
        f"{risk_configs}"
    )

    if best is None:

        raise RuntimeError(
            "No configuration satisfied "
            "the minimum trade requirement."
        )

    return best


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 90)
    print(
        "QUANTFORGE FAST "
        "RISK-ADJUSTED OPTIMIZER"
    )
    print("=" * 90)

    prices = load_prices()

    print()
    print("DATA")
    print("-" * 90)

    print(
        f"Start:        "
        f"{prices.index.min()}"
    )

    print(
        f"End:          "
        f"{prices.index.max()}"
    )

    print(
        f"Observations: "
        f"{len(prices)}"
    )

    print()
    print("RISK CONSTRAINTS")
    print("-" * 90)

    print(
        f"Minimum training entries: "
        f"{MIN_TRAIN_ENTRIES}"
    )

    print(
        f"Training window: "
        f"{TRAIN_YEARS} years"
    )

    print(
        f"Costs: "
        f"{FEE_BPS + SLIPPAGE_BPS + HALF_SPREAD_BPS:.1f} bps"
    )

    first_year = (
        prices.index.min().year
    )

    last_year = (
        prices.index.max().year
    )

    results = []

    # ============================================================
    # WALK FORWARD
    # ============================================================

    for test_year in range(
        first_year + TRAIN_YEARS,
        last_year + 1,
    ):

        train_start = pd.Timestamp(
            year=test_year - TRAIN_YEARS,
            month=1,
            day=1,
        )

        train_end = pd.Timestamp(
            year=test_year,
            month=1,
            day=1,
        )

        test_start = train_end

        test_end = pd.Timestamp(
            year=test_year + 1,
            month=1,
            day=1,
        )

        if (
            test_start
            > prices.index.max()
        ):

            continue

        print()
        print("=" * 90)
        print(
            f"TEST YEAR: {test_year}"
        )
        print("=" * 90)

        print(
            f"Training: "
            f"{train_start.date()} "
            f"-> "
            f"{train_end.date()}"
        )

        print(
            f"Testing:  "
            f"{test_start.date()} "
            f"-> "
            f"{test_end.date()}"
        )

        print()

        # --------------------------------------------------------
        # TRAINING
        # --------------------------------------------------------

        best = optimize_training(
            prices,
            train_start,
            train_end,
        )

        print()
        print(
            "SELECTED TRAINING CONFIGURATION"
        )
        print("-" * 90)

        print(
            f"Lookback:       "
            f"{int(best['lookback'])}"
        )

        print(
            f"Entry Z:        "
            f"{best['entry_z']:.2f}"
        )

        print(
            f"Exit Z:         "
            f"{best['exit_z']:.2f}"
        )

        print(
            f"Max Half-Life:  "
            f"{best['max_half_life']:.1f}"
        )

        print(
            f"Max Holding:    "
            f"{int(best['max_holding'])}"
        )

        print(
            f"Stop Z:         "
            f"{best['stop_z']:.2f}"
        )

        print(
            f"Vol Target:     "
            f"{best['vol_target']:.1%}"
        )

        print()

        print(
            f"Training CAGR:  "
            f"{best['cagr']:.3%}"
        )

        print(
            f"Training Sharpe:"
            f" {best['sharpe']:.3f}"
        )

        print(
            f"Training DD:    "
            f"{best['max_drawdown']:.3%}"
        )

        print(
            f"Training PF:    "
            f"{best['profit_factor']:.3f}"
        )

        print(
            f"Training entries:"
            f" {int(best['entries'])}"
        )

        # --------------------------------------------------------
        # OOS DATA
        # --------------------------------------------------------

        test = prices.loc[
            (
                prices.index
                >= test_start
            )
            & (
                prices.index
                < test_end
            )
        ].copy()

        test_config = (
            PairsTradingConfig(
                lookback=int(
                    best["lookback"]
                ),
                entry_z=float(
                    best["entry_z"]
                ),
                exit_z=float(
                    best["exit_z"]
                ),
                min_half_life=1.0,
                max_half_life=float(
                    best["max_half_life"]
                ),
            )
        )

        test_signals = (
            create_pairs_signals(
                test,
                test_config,
            )
        )

        oos = evaluate_risk_config(
            test_signals,
            int(
                best["max_holding"]
            ),
            float(
                best["stop_z"]
            ),
            float(
                best["vol_target"]
            ),
        )

        print()
        print(
            "OUT-OF-SAMPLE RESULT"
        )
        print("-" * 90)

        print(
            f"Return:         "
            f"{oos['return']:.3%}"
        )

        print(
            f"CAGR:           "
            f"{oos['cagr']:.3%}"
        )

        print(
            f"Sharpe:         "
            f"{oos['sharpe']:.3f}"
        )

        print(
            f"Max Drawdown:   "
            f"{oos['max_drawdown']:.3%}"
        )

        print(
            f"Profit Factor:  "
            f"{oos['profit_factor']:.3f}"
        )

        print(
            f"Entries:        "
            f"{oos['entries']}"
        )

        results.append(
            {
                "test_year": test_year,

                "lookback": int(
                    best["lookback"]
                ),

                "entry_z": float(
                    best["entry_z"]
                ),

                "exit_z": float(
                    best["exit_z"]
                ),

                "max_half_life": float(
                    best["max_half_life"]
                ),

                "max_holding": int(
                    best["max_holding"]
                ),

                "stop_z": float(
                    best["stop_z"]
                ),

                "vol_target": float(
                    best["vol_target"]
                ),

                "train_cagr": float(
                    best["cagr"]
                ),

                "train_sharpe": float(
                    best["sharpe"]
                ),

                "train_drawdown": float(
                    best["max_drawdown"]
                ),

                "train_entries": int(
                    best["entries"]
                ),

                "oos_return": float(
                    oos["return"]
                ),

                "oos_cagr": float(
                    oos["cagr"]
                ),

                "oos_sharpe": float(
                    oos["sharpe"]
                ),

                "oos_drawdown": float(
                    oos["max_drawdown"]
                ),

                "oos_profit_factor": float(
                    oos["profit_factor"]
                ),

                "oos_entries": int(
                    oos["entries"]
                ),
            }
        )

    # ============================================================
    # SAVE
    # ============================================================

    results_df = pd.DataFrame(
        results
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ============================================================
    # FINAL RESULTS
    # ============================================================

    print()
    print("=" * 90)
    print(
        "FINAL OUT-OF-SAMPLE RESULTS"
    )
    print("=" * 90)

    display = results_df.copy()

    display[
        "oos_return"
    ] *= 100

    display[
        "oos_cagr"
    ] *= 100

    display[
        "oos_drawdown"
    ] *= 100

    print(
        display[
            [
                "test_year",
                "lookback",
                "entry_z",
                "exit_z",
                "max_half_life",
                "max_holding",
                "stop_z",
                "vol_target",
                "oos_return",
                "oos_cagr",
                "oos_sharpe",
                "oos_drawdown",
                "oos_profit_factor",
                "oos_entries",
            ]
        ].to_string(
            index=False
        )
    )

    # ============================================================
    # AGGREGATE
    # ============================================================

    print()
    print("=" * 90)
    print(
        "AGGREGATE OOS SUMMARY"
    )
    print("=" * 90)

    print(
        f"Average OOS CAGR: "
        f"{results_df['oos_cagr'].mean():.3%}"
    )

    print(
        f"Average OOS Sharpe: "
        f"{results_df['oos_sharpe'].mean():.3f}"
    )

    print(
        f"Worst OOS Drawdown: "
        f"{results_df['oos_drawdown'].min():.3%}"
    )

    print(
        f"Average OOS Return: "
        f"{results_df['oos_return'].mean():.3%}"
    )

    positive_years = (
        results_df["oos_return"]
        > 0
    ).sum()

    print(
        f"Positive OOS years: "
        f"{positive_years}/"
        f"{len(results_df)}"
    )

    print()
    print(
        f"Saved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
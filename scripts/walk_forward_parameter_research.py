import itertools

import numpy as np
import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)
from quantforge.backtest.engine import run_pairs_backtest


DATA_PATH = "data/processed/ko_pep_daily.csv"
OUTPUT_PATH = "data/features/walk_forward_parameter_results.csv"


LOOKBACKS = [40, 60]
ENTRY_ZS = [1.75, 2.0, 2.25]
EXIT_ZS = [0.25, 0.5, 0.75]


def backtest(
    prices: pd.DataFrame,
    lookback: int,
    entry_z: float,
    exit_z: float,
) -> pd.DataFrame:

    config = PairsTradingConfig(
        lookback=lookback,
        entry_z=entry_z,
        exit_z=exit_z,
        hedge_ratio=1.0,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    return run_pairs_backtest(
        signals,
        fee_bps=5.0,
        slippage_bps=2.0,
        half_spread_bps=1.0,
    )


def metrics(result: pd.DataFrame) -> dict:

    returns = result["net_return"]

    total_return = result["equity"].iloc[-1] - 1

    years = len(result) / 252

    cagr = (
        (1 + total_return) ** (1 / years) - 1
        if years > 0 and total_return > -1
        else -1
    )

    volatility = returns.std()

    sharpe = (
        returns.mean() / volatility * np.sqrt(252)
        if volatility > 0
        else 0
    )

    max_drawdown = result["drawdown"].min()

    changes = (
        result["position"]
        .diff()
        .abs()
        .fillna(result["position"].abs())
    )

    position_changes = int(
        (changes > 0).sum()
    )

    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())

    profit_factor = (
        gains / losses
        if losses > 0
        else 0
    )

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "position_changes": position_changes,
    }


def parameter_score(m: dict) -> float:
    """
    Robust parameter score.

    Rewards:
        Sharpe
        CAGR
        Profit factor

    Penalizes:
        Drawdown
        Excessive trading

    This is deliberately not based on return alone.
    """

    drawdown_penalty = abs(m["max_drawdown"])

    turnover_penalty = (
        m["position_changes"] / 1000
    )

    return (
        m["sharpe"]
        + m["cagr"]
        + 0.25 * (m["profit_factor"] - 1)
        - drawdown_penalty
        - turnover_penalty
    )


def optimize(
    train: pd.DataFrame,
) -> dict:

    candidates = []

    for (
        lookback,
        entry_z,
        exit_z,
    ) in itertools.product(
        LOOKBACKS,
        ENTRY_ZS,
        EXIT_ZS,
    ):

        if entry_z <= exit_z:
            continue

        result = backtest(
            train,
            lookback,
            entry_z,
            exit_z,
        )

        m = metrics(result)

        candidates.append(
            {
                "lookback": lookback,
                "entry_z": entry_z,
                "exit_z": exit_z,
                **m,
                "score": parameter_score(m),
            }
        )

    candidates_df = pd.DataFrame(
        candidates
    )

    # Require a minimum amount of activity.
    candidates_df = candidates_df[
        candidates_df["position_changes"] >= 20
    ]

    candidates_df = candidates_df.sort_values(
        "score",
        ascending=False,
    )

    return candidates_df.iloc[0].to_dict()


def main():

    prices = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    ).set_index("date")

    prices = prices.sort_index()

    # --------------------------------------------------
    # Walk-forward windows
    #
    # Train → next year test
    # --------------------------------------------------

    windows = [
        (
            "2020-01-01",
            "2021-12-31",
            "2022-01-01",
            "2022-12-31",
        ),
        (
            "2020-01-01",
            "2022-12-31",
            "2023-01-01",
            "2023-12-31",
        ),
        (
            "2020-01-01",
            "2023-12-31",
            "2024-01-01",
            "2024-12-31",
        ),
    ]

    results = []

    print()
    print("=" * 80)
    print("QUANTFORGE WALK-FORWARD PARAMETER RESEARCH")
    print("=" * 80)

    for (
        train_start,
        train_end,
        test_start,
        test_end,
    ) in windows:

        train = prices.loc[
            train_start:train_end
        ]

        test = prices.loc[
            test_start:test_end
        ]

        print()
        print(
            f"TRAIN: {train_start} → {train_end}"
        )
        print(
            f"TEST:  {test_start} → {test_end}"
        )

        best = optimize(train)

        lookback = int(best["lookback"])
        entry_z = float(best["entry_z"])
        exit_z = float(best["exit_z"])

        test_result = backtest(
            test,
            lookback,
            entry_z,
            exit_z,
        )

        test_metrics = metrics(
            test_result
        )

        print(
            f"Selected: "
            f"lookback={lookback}, "
            f"entry_z={entry_z}, "
            f"exit_z={exit_z}"
        )

        print(
            f"Test Return: "
            f"{test_metrics['total_return'] * 100:.3f}%"
        )

        print(
            f"Test CAGR: "
            f"{test_metrics['cagr'] * 100:.3f}%"
        )

        print(
            f"Test Sharpe: "
            f"{test_metrics['sharpe']:.3f}"
        )

        print(
            f"Test Max DD: "
            f"{test_metrics['max_drawdown'] * 100:.3f}%"
        )

        print(
            f"Test Profit Factor: "
            f"{test_metrics['profit_factor']:.3f}"
        )

        print(
            f"Test Position Changes: "
            f"{test_metrics['position_changes']}"
        )

        results.append(
            {
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "lookback": lookback,
                "entry_z": entry_z,
                "exit_z": exit_z,
                **test_metrics,
            }
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("=" * 80)
    print("WALK-FORWARD SUMMARY")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "total_return": "{:.4f}".format,
                "cagr": "{:.4f}".format,
                "sharpe": "{:.3f}".format,
                "max_drawdown": "{:.4f}".format,
                "profit_factor": "{:.3f}".format,
            },
        )
    )

    print()
    print(
        f"Saved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
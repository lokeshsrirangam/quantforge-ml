import itertools

import pandas as pd

from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)
from quantforge.backtest.engine import run_pairs_backtest


DATA_PATH = "data/processed/ko_pep_daily.csv"
OUTPUT_PATH = "data/features/parameter_research.csv"


LOOKBACKS = [10, 20, 30, 40, 60]
ENTRY_ZS = [1.5, 1.75, 2.0, 2.25, 2.5]
EXIT_ZS = [0.25, 0.5, 0.75, 1.0]


def calculate_metrics(backtest: pd.DataFrame) -> dict:

    returns = backtest["net_return"]

    total_return = (
        backtest["equity"].iloc[-1] - 1
    )

    years = len(backtest) / 252

    if years > 0 and total_return > -1:
        cagr = (
            (1 + total_return) ** (1 / years)
            - 1
        )
    else:
        cagr = -1.0

    std = returns.std()

    sharpe = (
        returns.mean() / std * (252 ** 0.5)
        if std > 0
        else 0.0
    )

    max_drawdown = backtest["drawdown"].min()

    position_changes = (
        backtest["position"]
        .diff()
        .abs()
        .fillna(
            backtest["position"].abs()
        )
    )

    trades = int(
        (position_changes > 0).sum()
    )

    winning_days = (
        returns[returns > 0].sum()
    )

    losing_days = abs(
        returns[returns < 0].sum()
    )

    profit_factor = (
        winning_days / losing_days
        if losing_days > 0
        else 0.0
    )

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "position_changes": trades,
    }


def main():

    prices = pd.read_csv(
        DATA_PATH,
        parse_dates=["date"],
    ).set_index("date")

    results = []

    combinations = list(
        itertools.product(
            LOOKBACKS,
            ENTRY_ZS,
            EXIT_ZS,
        )
    )

    print(
        f"Testing {len(combinations)} parameter combinations..."
    )

    for lookback, entry_z, exit_z in combinations:

        if entry_z <= exit_z:
            continue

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

        backtest = run_pairs_backtest(
            signals,
            fee_bps=5.0,
            slippage_bps=2.0,
            half_spread_bps=1.0,
        )

        metrics = calculate_metrics(
            backtest
        )

        results.append(
            {
                "lookback": lookback,
                "entry_z": entry_z,
                "exit_z": exit_z,
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "sharpe",
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("=" * 80)
    print("PARAMETER RESEARCH")
    print("=" * 80)

    print(
        results_df.head(15).to_string(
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
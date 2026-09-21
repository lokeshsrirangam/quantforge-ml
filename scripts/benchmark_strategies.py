"""Compare fixed-hedge, dynamic-hedge, and regime-filtered strategies."""

from pathlib import Path

import numpy as np
import pandas as pd

from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import (
    PairsTradingConfig,
    create_pairs_signals,
)


DATA_PATH = Path("data/processed/ko_pep_daily.csv")

LOOKBACK = 60
ENTRY_Z = 1.5
EXIT_Z = 0.25

FEE_BPS = 5.0
SLIPPAGE_BPS = 2.0
HALF_SPREAD_BPS = 1.0


def load_prices() -> pd.DataFrame:
    prices = pd.read_csv(
        DATA_PATH,
        index_col=0,
        parse_dates=True,
    )

    prices.columns = [
        str(column).strip().lower()
        for column in prices.columns
    ]

    required = {"asset_a", "asset_b"}

    if not required.issubset(prices.columns):
        raise ValueError(
            f"Expected columns {sorted(required)}, "
            f"found {list(prices.columns)}"
        )

    return (
        prices[["asset_a", "asset_b"]]
        .dropna()
        .sort_index()
    )


def run_backtest(signals: pd.DataFrame) -> pd.DataFrame:
    return run_pairs_backtest(
        signals,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        half_spread_bps=HALF_SPREAD_BPS,
    )


def calculate_metrics(
    result: pd.DataFrame,
) -> dict:
    equity = result["equity"]

    total_return = equity.iloc[-1] - 1.0

    years = len(result) / 252

    annualized_return = (
        equity.iloc[-1] ** (1 / years) - 1
        if years > 0
        else np.nan
    )

    daily_returns = result["net_return"]

    volatility = daily_returns.std()

    sharpe = (
        daily_returns.mean()
        / volatility
        * np.sqrt(252)
        if volatility > 0
        else np.nan
    )

    max_drawdown = result["drawdown"].min()

    position_changes = (
        result["position"]
        .diff()
        .abs()
        .fillna(result["position"].abs())
    )

    trades = int(
        (position_changes > 0).sum()
    )

    gross_profit = result.loc[
        result["net_return"] > 0,
        "net_return",
    ].sum()

    gross_loss = -result.loc[
        result["net_return"] < 0,
        "net_return",
    ].sum()

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "trades": trades,
    }


def fixed_hedge_strategy(
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Original strategy with fixed hedge ratio = 1."""

    spread = (
        np.log(prices["asset_a"])
        - np.log(prices["asset_b"])
    )

    mean = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK,
    ).mean()

    std = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK,
    ).std(ddof=0)

    z = (
        spread - mean
    ) / std.replace(0, np.nan)

    target = pd.Series(
        np.nan,
        index=prices.index,
    )

    target = target.mask(
        z <= -ENTRY_Z,
        1.0,
    )

    target = target.mask(
        z >= ENTRY_Z,
        -1.0,
    )

    target = target.mask(
        z.abs() <= EXIT_Z,
        0.0,
    )

    target = (
        target
        .ffill()
        .fillna(0.0)
        .shift(1)
        .fillna(0.0)
    )

    signals = prices.copy()

    signals["target_position"] = target

    return run_backtest(signals)


def dynamic_hedge_no_regime(
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Dynamic hedge ratio without the regime filter.

    This is the controlled experiment that tells us
    whether dynamic hedge estimation itself adds value.
    """

    log_a = np.log(prices["asset_a"])
    log_b = np.log(prices["asset_b"])

    covariance = (
        log_a
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK,
        )
        .cov(log_b)
    )

    variance = (
        log_b
        .rolling(
            LOOKBACK,
            min_periods=LOOKBACK,
        )
        .var()
    )

    hedge_ratio = (
        covariance
        / variance.replace(0, np.nan)
    ).clip(
        lower=0.05,
        upper=3.0,
    ).fillna(1.0)

    spread = (
        log_a
        - hedge_ratio * log_b
    )

    mean = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK,
    ).mean()

    std = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK,
    ).std(ddof=0)

    z = (
        spread - mean
    ) / std.replace(0, np.nan)

    target = pd.Series(
        np.nan,
        index=prices.index,
    )

    target = target.mask(
        z <= -ENTRY_Z,
        1.0,
    )

    target = target.mask(
        z >= ENTRY_Z,
        -1.0,
    )

    target = target.mask(
        z.abs() <= EXIT_Z,
        0.0,
    )

    target = (
        target
        .ffill()
        .fillna(0.0)
        .shift(1)
        .fillna(0.0)
    )

    signals = prices.copy()

    signals["target_position"] = target

    return run_backtest(signals)


def dynamic_hedge_regime(
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Current QuantForge strategy."""

    config = PairsTradingConfig(
        lookback=LOOKBACK,
        entry_z=ENTRY_Z,
        exit_z=EXIT_Z,
    )

    signals = create_pairs_signals(
        prices,
        config,
    )

    return run_backtest(signals)


def main() -> None:
    print("=" * 90)
    print("QUANTFORGE ML — STRATEGY ABLATION STUDY")
    print("=" * 90)

    prices = load_prices()

    print()
    print("Data")
    print("-" * 90)
    print(f"Start:        {prices.index.min()}")
    print(f"End:          {prices.index.max()}")
    print(f"Observations: {len(prices)}")

    print()
    print("Configuration")
    print("-" * 90)
    print(f"Lookback:     {LOOKBACK}")
    print(f"Entry Z:      {ENTRY_Z}")
    print(f"Exit Z:       {EXIT_Z}")
    print(f"Costs:        {FEE_BPS + SLIPPAGE_BPS + HALF_SPREAD_BPS} bps")

    print()
    print("Running Strategy A...")
    fixed = fixed_hedge_strategy(prices)

    print("Running Strategy B...")
    dynamic = dynamic_hedge_no_regime(prices)

    print("Running Strategy C...")
    regime = dynamic_hedge_regime(prices)

    results = {
        "Fixed Hedge": calculate_metrics(fixed),
        "Dynamic Hedge": calculate_metrics(dynamic),
        "Dynamic + Regime": calculate_metrics(regime),
    }

    print()
    print("=" * 90)
    print("STRATEGY COMPARISON")
    print("=" * 90)

    print(
        f"{'Strategy':<22}"
        f"{'Return':>12}"
        f"{'CAGR':>12}"
        f"{'Sharpe':>10}"
        f"{'Max DD':>12}"
        f"{'PF':>10}"
        f"{'Trades':>10}"
    )

    print("-" * 90)

    for name, metrics in results.items():
        print(
            f"{name:<22}"
            f"{metrics['total_return'] * 100:>11.3f}%"
            f"{metrics['annualized_return'] * 100:>11.3f}%"
            f"{metrics['sharpe']:>10.3f}"
            f"{metrics['max_drawdown'] * 100:>11.3f}%"
            f"{metrics['profit_factor']:>10.3f}"
            f"{metrics['trades']:>10}"
        )

    print()
    print("=" * 90)
    print("INTERPRETATION")
    print("=" * 90)

    print(
        """
Strategy A:
Fixed hedge ratio baseline.

Strategy B:
Dynamic hedge ratio without regime filtering.

Strategy C:
Dynamic hedge ratio + mean-reversion regime filter.

The purpose of this experiment is NOT to select the strategy
based on one metric. It tells us which components are actually
contributing to the change in performance.
"""
    )

    latest = regime.iloc[-1]

    print("=" * 90)
    print("CURRENT REGIME STRATEGY STATE")
    print("=" * 90)

    print(
        f"Hedge Ratio: {latest['hedge_ratio']:.4f}"
    )

    print(
        f"Z-Score:     {latest['z_score']:.4f}"
    )

    print(
        f"Half-Life:   {latest['half_life']:.2f}"
    )

    print(
        f"Regime:      {latest['regime']}"
    )

    print(
        f"Position:    {latest['target_position']:.1f}"
    )


if __name__ == "__main__":
    main()
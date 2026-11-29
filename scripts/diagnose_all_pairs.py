from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data/processed/multi_pair")

LOOKBACK = 60
ENTRY_Z = 1.5
EXIT_Z = 0.25

MIN_HALF_LIFE = 2
MAX_HALF_LIFE = 60

COST_BPS = 8
COST = COST_BPS / 10_000


def hedge_ratio(a, b):
    cov = a.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).cov(b)

    var = b.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).var()

    return (
        cov / var.replace(0, np.nan)
    ).clip(0.05, 3.0).ffill().fillna(1.0)


def half_life(spread):

    lag = spread.shift(1)
    change = spread.diff()

    cov = lag.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).cov(change)

    var = lag.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).var()

    beta = cov / var.replace(0, np.nan)

    beta = beta.where(beta < 0)

    return (
        -np.log(2) / beta
    ).clip(0.1, 200)


def backtest(df):

    log_a = np.log(df["asset_a"])
    log_b = np.log(df["asset_b"])

    beta = hedge_ratio(
        log_a,
        log_b
    )

    spread = (
        log_a
        - beta * log_b
    )

    mean = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).mean()

    std = spread.rolling(
        LOOKBACK,
        min_periods=LOOKBACK
    ).std(ddof=0)

    z = (
        (spread - mean)
        / std.replace(0, np.nan)
    )

    hl = half_life(spread)

    allowed = (
        hl.between(
            MIN_HALF_LIFE,
            MAX_HALF_LIFE
        )
    )

    target = pd.Series(
        np.nan,
        index=df.index
    )

    target.loc[
        (z <= -ENTRY_Z) & allowed
    ] = 1

    target.loc[
        (z >= ENTRY_Z) & allowed
    ] = -1

    target.loc[
        z.abs() <= EXIT_Z
    ] = 0

    target = (
        target
        .ffill()
        .fillna(0)
    )

    position = target.shift(1).fillna(0)

    a_ret = (
        df["asset_a"]
        .pct_change()
        .fillna(0)
    )

    b_ret = (
        df["asset_b"]
        .pct_change()
        .fillna(0)
    )

    gross = (
        position
        * 0.5
        * (a_ret - b_ret)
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

    net = gross - cost

    equity = (
        1 + net
    ).cumprod()

    total_return = (
        equity.iloc[-1] - 1
    )

    years = (
        len(df) / 252
    )

    cagr = (
        (1 + total_return)
        ** (1 / years)
        - 1
    )

    volatility = net.std()

    sharpe = (
        np.sqrt(252)
        * net.mean()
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

    winning = net[net > 0].sum()

    losing = -net[net < 0].sum()

    pf = (
        winning / losing
        if losing > 0
        else np.inf
    )

    trades = (
        position.diff()
        .abs()
        .gt(0)
        .sum()
    )

    active_days = (
        position != 0
    ).sum()

    win_rate = (
        (net[position != 0] > 0)
        .mean()
        if active_days > 0
        else 0
    )

    return {
        "pair": "",
        "return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "profit_factor": pf,
        "trades": trades,
        "active_days": active_days,
        "win_rate": win_rate,
    }


def main():

    results = []

    files = sorted(
        DATA_DIR.glob("*.csv")
    )

    for path in files:

        df = pd.read_csv(
            path,
            index_col=0
        )

        df.index = pd.to_datetime(
            df.index
        )

        metrics = backtest(df)

        metrics["pair"] = (
            path.stem.upper()
        )

        results.append(metrics)

    result = pd.DataFrame(
        results
    )

    result = result.sort_values(
        "sharpe",
        ascending=False
    )

    print()
    print("=" * 110)
    print("INDIVIDUAL PAIR DIAGNOSTIC")
    print("=" * 110)

    print(
        result.to_string(
            index=False,
            formatters={
                "return": "{:.2%}".format,
                "cagr": "{:.2%}".format,
                "sharpe": "{:.3f}".format,
                "max_dd": "{:.2%}".format,
                "profit_factor": "{:.3f}".format,
                "win_rate": "{:.2%}".format,
            }
        )
    )


if __name__ == "__main__":
    main()
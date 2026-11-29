"""
QuantForge Multi-Pair Statistical Arbitrage Screening

Screens candidate pairs using:
    1. Correlation
    2. Engle-Granger cointegration
    3. Spread volatility
    4. Estimated half-life
    5. Number of observations

This is an exploratory screening step.
Final pair selection should later be performed inside
walk-forward training windows to avoid look-ahead bias.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


DATA_DIR = Path(
    "data/processed/multi_pair"
)

OUTPUT_PATH = Path(
    "data/features/multi_pair_screening.csv"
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


def calculate_half_life(
    spread: pd.Series,
) -> float:

    spread = spread.dropna()

    if len(spread) < 30:
        return np.nan

    lag = spread.shift(1)

    change = spread.diff()

    data = pd.DataFrame(
        {
            "lag": lag,
            "change": change,
        }
    ).dropna()

    if len(data) < 30:
        return np.nan

    x = data["lag"].to_numpy()
    y = data["change"].to_numpy()

    beta = (
        np.polyfit(
            x,
            y,
            1,
        )[0]
    )

    if beta >= 0:
        return np.inf

    half_life = (
        -np.log(2.0) / beta
    )

    return float(
        np.clip(
            half_life,
            0.1,
            1000.0,
        )
    )


def analyze_pair(
    path: Path,
) -> dict:

    data = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True,
    )

    data = data[
        [
            "asset_a",
            "asset_b",
        ]
    ].dropna()

    if len(data) < 100:
        raise ValueError(
            "Insufficient observations"
        )

    asset_a = data["asset_a"]
    asset_b = data["asset_b"]

    log_a = np.log(asset_a)
    log_b = np.log(asset_b)

    correlation = (
        log_a.corr(log_b)
    )

    # --------------------------------------------------------------
    # OLS hedge ratio
    # --------------------------------------------------------------

    covariance = np.cov(
        log_a,
        log_b,
        ddof=1,
    )[0, 1]

    variance = np.var(
        log_b,
        ddof=1,
    )

    if variance <= 0:
        hedge_ratio = np.nan
    else:
        hedge_ratio = (
            covariance / variance
        )

    if not np.isfinite(
        hedge_ratio
    ):
        return {
            "pair": path.stem.upper(),
            "observations": len(data),
            "correlation": correlation,
            "hedge_ratio": np.nan,
            "cointegration_pvalue": np.nan,
            "half_life": np.nan,
            "spread_volatility": np.nan,
        }

    hedge_ratio = float(
        np.clip(
            hedge_ratio,
            0.05,
            3.0,
        )
    )

    # --------------------------------------------------------------
    # Spread
    # --------------------------------------------------------------

    spread = (
        log_a
        - hedge_ratio * log_b
    )

    # --------------------------------------------------------------
    # Cointegration
    # --------------------------------------------------------------

    try:

        coint_stat, pvalue, _ = coint(
            log_a,
            log_b,
        )

    except Exception:

        coint_stat = np.nan
        pvalue = np.nan

    # --------------------------------------------------------------
    # Half-life
    # --------------------------------------------------------------

    half_life = calculate_half_life(
        spread
    )

    # --------------------------------------------------------------
    # Spread volatility
    # --------------------------------------------------------------

    spread_change = (
        spread.diff()
    )

    spread_volatility = (
        spread_change.std()
        * np.sqrt(252.0)
    )

    # --------------------------------------------------------------
    # Z-score statistics
    # --------------------------------------------------------------

    rolling_mean = (
        spread
        .rolling(
            60,
            min_periods=60,
        )
        .mean()
    )

    rolling_std = (
        spread
        .rolling(
            60,
            min_periods=60,
        )
        .std()
    )

    z_score = (
        (
            spread
            - rolling_mean
        )
        / rolling_std
    ).dropna()

    if len(z_score) > 0:

        extreme_rate = (
            z_score.abs() >= 1.5
        ).mean()

        extreme_2_rate = (
            z_score.abs() >= 2.0
        ).mean()

    else:

        extreme_rate = 0.0
        extreme_2_rate = 0.0

    return {
        "pair": path.stem.upper(),
        "observations": len(data),
        "correlation": correlation,
        "hedge_ratio": hedge_ratio,
        "cointegration_pvalue": pvalue,
        "half_life": half_life,
        "spread_volatility": spread_volatility,
        "z_abs_ge_1.5": extreme_rate,
        "z_abs_ge_2.0": extreme_2_rate,
    }


def main():

    print("=" * 90)
    print(
        "QUANTFORGE MULTI-PAIR SCREENING"
    )
    print("=" * 90)

    results = []

    for filename in PAIR_FILES:

        path = DATA_DIR / filename

        print(
            f"Analyzing {filename}..."
        )

        try:

            result = analyze_pair(
                path
            )

            results.append(result)

        except Exception as exc:

            print(
                f"FAILED: {exc}"
            )

    results = pd.DataFrame(
        results
    )

    # --------------------------------------------------------------
    # Quality flags
    # --------------------------------------------------------------

    results["cointegrated_10pct"] = (
        results[
            "cointegration_pvalue"
        ]
        < 0.10
    )

    results["reasonable_half_life"] = (
        results["half_life"]
        .between(
            2.0,
            60.0,
        )
    )

    results["high_correlation"] = (
        results["correlation"]
        >= 0.70
    )

    results["eligible"] = (
        results["cointegrated_10pct"]
        & results["reasonable_half_life"]
    )

    # --------------------------------------------------------------
    # Screening score
    # --------------------------------------------------------------

    # Lower p-value is better.
    # Half-life closer to 10–30 days is generally more useful
    # for this daily mean-reversion strategy.

    p_score = (
        -np.log10(
            results[
                "cointegration_pvalue"
            ].clip(
                lower=1e-10
            )
        )
    )

    half_life_distance = (
        (
            results["half_life"]
            - 20.0
        )
        .abs()
    )

    half_life_score = (
        1.0
        / (
            1.0
            + half_life_distance
        )
    )

    correlation_score = (
        results[
            "correlation"
        ].clip(
            lower=0.0
        )
    )

    results["screen_score"] = (
        0.50 * p_score
        + 2.00 * half_life_score
        + 1.00 * correlation_score
    )

    results = results.sort_values(
        [
            "eligible",
            "screen_score",
        ],
        ascending=[
            False,
            False,
        ],
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("=" * 90)
    print(
        "PAIR SCREENING RESULTS"
    )
    print("=" * 90)

    display_columns = [
        "pair",
        "observations",
        "correlation",
        "hedge_ratio",
        "cointegration_pvalue",
        "half_life",
        "spread_volatility",
        "z_abs_ge_1.5",
        "z_abs_ge_2.0",
        "eligible",
    ]

    print(
        results[
            display_columns
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 90)
    print(
        "ELIGIBLE PAIRS"
    )
    print("=" * 90)

    eligible = results[
        results["eligible"]
    ]

    if eligible.empty:

        print(
            "No pairs passed the screening criteria."
        )

    else:

        for pair in eligible[
            "pair"
        ]:

            print(
                f"  ✓ {pair}"
            )

    print()
    print(
        f"Saved: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
"""Regime-aware statistical arbitrage strategy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairsTradingConfig:
    lookback: int = 60
    entry_z: float = 1.5
    exit_z: float = 0.25

    min_half_life: float = 1.0
    max_half_life: float = 30.0

    def __post_init__(self) -> None:
        if self.lookback < 5:
            raise ValueError("lookback must be at least 5")

        if self.entry_z <= self.exit_z:
            raise ValueError(
                "entry_z must be greater than exit_z"
            )

        if self.min_half_life <= 0:
            raise ValueError(
                "min_half_life must be positive"
            )

        if self.max_half_life <= self.min_half_life:
            raise ValueError(
                "max_half_life must be greater than min_half_life"
            )


def _rolling_hedge_ratio(
    log_a: pd.Series,
    log_b: pd.Series,
    window: int,
) -> pd.Series:
    """Estimate rolling OLS hedge ratio."""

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

    beta = covariance / variance.replace(
        0,
        np.nan,
    )

    beta = beta.clip(
        lower=0.05,
        upper=3.0,
    )

    # ---------------------------------------------------------
    # Fallback for degenerate windows.
    #
    # If asset B has zero variance, OLS cannot estimate beta.
    # Use 1.0 temporarily so the spread calculation remains
    # well-defined.
    # ---------------------------------------------------------

    beta = beta.fillna(1.0)

    return beta


def _rolling_half_life(
    spread: pd.Series,
    window: int,
) -> pd.Series:
    """Estimate rolling mean-reversion half-life."""

    lagged_spread = spread.shift(1)

    spread_change = spread.diff()

    covariance = (
        lagged_spread
        .rolling(
            window,
            min_periods=window,
        )
        .cov(spread_change)
    )

    variance = (
        lagged_spread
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

    # Negative beta indicates mean reversion.
    beta = beta.where(beta < 0)

    half_life = (
        -np.log(2) / beta
    )

    return half_life.clip(
        lower=0.1,
        upper=100.0,
    )


def create_pairs_signals(
    prices: pd.DataFrame,
    config: PairsTradingConfig,
) -> pd.DataFrame:
    """
    Create dynamic-hedge-ratio statistical arbitrage signals.

    Positive position:
        Long asset A
        Short asset B

    Negative position:
        Short asset A
        Long asset B

    Signals are shifted by one bar to prevent look-ahead bias.
    """

    required = {
        "asset_a",
        "asset_b",
    }

    if not required.issubset(prices.columns):
        raise ValueError(
            "prices must contain asset_a and asset_b columns"
        )

    if (
        prices[["asset_a", "asset_b"]] <= 0
    ).any().any():
        raise ValueError(
            "prices must be positive"
        )

    result = (
        prices.copy()
        .sort_index()
    )

    # =========================================================
    # 1. Log prices
    # =========================================================

    log_a = np.log(
        result["asset_a"]
    )

    log_b = np.log(
        result["asset_b"]
    )

    # =========================================================
    # 2. Dynamic hedge ratio
    # =========================================================

    result["hedge_ratio"] = (
        _rolling_hedge_ratio(
            log_a,
            log_b,
            config.lookback,
        )
    )

    # =========================================================
    # 3. Dynamic spread
    # =========================================================

    result["spread"] = (
        log_a
        - result["hedge_ratio"] * log_b
    )

    # =========================================================
    # 4. Rolling spread statistics
    # =========================================================

    rolling_mean = (
        result["spread"]
        .rolling(
            config.lookback,
            min_periods=config.lookback,
        )
        .mean()
    )

    rolling_std = (
        result["spread"]
        .rolling(
            config.lookback,
            min_periods=config.lookback,
        )
        .std(ddof=0)
    )

    result["z_score"] = (
        result["spread"]
        - rolling_mean
    ) / rolling_std.replace(
        0,
        np.nan,
    )

    result["absolute_z_score"] = (
        result["z_score"].abs()
    )

    result["z_score_change_1d"] = (
        result["z_score"].diff()
    )

    result["spread_change_1d"] = (
        result["spread"].diff()
    )

    result["spread_volatility"] = (
        result["spread"]
        .diff()
        .rolling(
            20,
            min_periods=5,
        )
        .std()
    )

    # =========================================================
    # 5. Half-life
    # =========================================================

    result["half_life"] = (
        _rolling_half_life(
            result["spread"],
            config.lookback,
        )
    )

    # =========================================================
    # 6. Regime
    # =========================================================

    result["regime"] = np.where(
        result["half_life"].between(
            config.min_half_life,
            config.max_half_life,
        ),
        "MEAN_REVERTING",
        "TRENDING",
    )

    # =========================================================
    # 7. Basic statistical-arbitrage entry
    # =========================================================

    long_condition = (
        result["z_score"]
        <= -config.entry_z
    )

    short_condition = (
        result["z_score"]
        >= config.entry_z
    )

    exit_condition = (
        result["absolute_z_score"]
        <= config.exit_z
    )

    # =========================================================
    # 8. Regime filter
    # =========================================================
    #
    # Only apply the regime filter when half-life can actually
    # be estimated.
    #
    # If half-life is unavailable, we preserve the basic
    # statistical signal rather than silently removing it.
    # =========================================================

    half_life_available = (
        result["half_life"].notna()
    )

    mean_reverting_regime = (
        result["regime"]
        == "MEAN_REVERTING"
    )

    regime_allowed = (
        (~half_life_available)
        | mean_reverting_regime
    )

    long_condition = (
        long_condition
        & regime_allowed
    )

    short_condition = (
        short_condition
        & regime_allowed
    )

    # =========================================================
    # 9. Target positions
    # =========================================================

    target = pd.Series(
        np.nan,
        index=result.index,
        dtype=float,
    )

    target = target.mask(
        long_condition,
        1.0,
    )

    target = target.mask(
        short_condition,
        -1.0,
    )

    target = target.mask(
        exit_condition,
        0.0,
    )

    # =========================================================
    # 10. Maintain position state
    # =========================================================

    target = (
        target
        .ffill()
        .fillna(0.0)
    )

    # =========================================================
    # 11. One-bar execution delay
    # =========================================================

    result["target_position"] = (
        target
        .shift(1)
        .fillna(0.0)
    )

    return result
"""A transparent, market-neutral pairs-trading signal baseline."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairsTradingConfig:
    lookback: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.5
    hedge_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.lookback < 5:
            raise ValueError("lookback must be at least 5 bars")
        if self.entry_z <= self.exit_z:
            raise ValueError("entry_z must be greater than exit_z")
        if self.hedge_ratio <= 0:
            raise ValueError("hedge_ratio must be positive")


def create_pairs_signals(prices: pd.DataFrame, config: PairsTradingConfig) -> pd.DataFrame:
    """Return spread statistics and target positions using only completed bars.

    A positive position means long asset A and short asset B. Signals are shifted
    one bar, preventing a same-bar look-ahead assumption in the backtest.
    """
    required = {"asset_a", "asset_b"}
    if not required.issubset(prices.columns):
        raise ValueError("prices must contain asset_a and asset_b columns")
    if (prices[list(required)] <= 0).any().any():
        raise ValueError("prices must be positive")

    result = prices.copy().sort_index()
    result["spread"] = np.log(result["asset_a"]) - config.hedge_ratio * np.log(result["asset_b"])
    rolling_mean = result["spread"].rolling(config.lookback, min_periods=config.lookback).mean()
    rolling_std = result["spread"].rolling(config.lookback, min_periods=config.lookback).std(ddof=0)
    result["z_score"] = (result["spread"] - rolling_mean) / rolling_std.replace(0, np.nan)

    target = pd.Series(np.nan, index=result.index, dtype=float)
    target = target.mask(result["z_score"] <= -config.entry_z, 1.0)
    target = target.mask(result["z_score"] >= config.entry_z, -1.0)
    target = target.mask(result["z_score"].abs() <= config.exit_z, 0.0)
    result["target_position"] = target.ffill().fillna(0.0).shift(1).fillna(0.0)
    return result

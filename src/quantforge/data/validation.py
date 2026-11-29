"""Input validation for historical price panels."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_PRICE_COLUMNS = ("asset_a", "asset_b")


def validate_price_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, validated two-asset price panel.

    Duplicate timestamps, missing/non-finite values, and non-positive prices
    are rejected instead of being silently dropped or repaired.
    """
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame")
    missing = set(REQUIRED_PRICE_COLUMNS).difference(prices.columns)
    if missing:
        raise ValueError(f"prices is missing columns: {sorted(missing)}")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must have a DatetimeIndex")
    if prices.index.has_duplicates:
        raise ValueError("prices must not contain duplicate timestamps")

    result = prices.loc[:, list(REQUIRED_PRICE_COLUMNS)].copy().sort_index(kind="stable")
    try:
        values = result.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("prices must contain numeric values") from error
    if not np.isfinite(values).all():
        raise ValueError("prices must not contain missing or non-finite values")
    if (values <= 0).any():
        raise ValueError("prices must be positive")
    result = result.astype(float)
    return result

"""Fee-aware vectorized backtest for a dollar-neutral pairs position."""

import pandas as pd


def run_pairs_backtest(
    signals: pd.DataFrame,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    half_spread_bps: float = 1.0,
    position_size: float = 1.0,
) -> pd.DataFrame:
    """Run a pairs-trading backtest with realistic trading costs.

    Args:
        signals: DataFrame containing asset_a, asset_b, target_position.
        fee_bps: Broker/exchange fee in basis points.
        slippage_bps: Expected worse execution price in basis points.
        half_spread_bps: Estimated bid-ask spread cost in basis points.
        position_size: Strategy size from 0 to 1.

    Returns:
        DataFrame containing returns, costs, equity, and drawdown.
    """

    required_columns = {
        "asset_a",
        "asset_b",
        "target_position",
    }

    if not required_columns.issubset(signals.columns):
        raise ValueError(
            f"signals must contain {sorted(required_columns)}"
        )

    if fee_bps < 0 or slippage_bps < 0 or half_spread_bps < 0:
        raise ValueError("Trading costs cannot be negative.")

    if position_size <= 0 or position_size > 1:
        raise ValueError(
            "position_size must be greater than 0 and at most 1."
        )

    result = signals.copy().sort_index()

    asset_a_return = result["asset_a"].pct_change().fillna(0.0)
    asset_b_return = result["asset_b"].pct_change().fillna(0.0)

    # 1 = long Asset A and short Asset B
    # -1 = short Asset A and long Asset B
    # 0 = no trade
    position = (
        result["target_position"].fillna(0.0)
        * position_size
    )

    result["position"] = position

    # Dollar-neutral pair return:
    # half of portfolio follows Asset A, half follows Asset B.
    result["gross_return"] = position * 0.5 * (
        asset_a_return - asset_b_return
    )

    # Turnover measures how much the position changed.
    result["turnover"] = position.diff().abs().fillna(
        position.abs()
    )

    total_cost_bps = (
        fee_bps
        + slippage_bps
        + half_spread_bps
    )

    result["cost"] = (
        result["turnover"]
        * total_cost_bps
        / 10_000
    )

    result["net_return"] = (
        result["gross_return"]
        - result["cost"]
    )

    result["equity"] = (
        1 + result["net_return"]
    ).cumprod()

    result["drawdown"] = (
        result["equity"]
        / result["equity"].cummax()
        - 1
    )

    return result

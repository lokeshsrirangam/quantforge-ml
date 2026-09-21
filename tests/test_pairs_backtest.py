import pandas as pd
import pytest

from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import PairsTradingConfig, create_pairs_signals


def test_signal_is_delayed_by_one_bar() -> None:
    prices = pd.DataFrame(
        {"asset_a": [100, 100, 100, 100, 80, 80, 80], "asset_b": [100, 100, 100, 100, 100, 100, 100]},
        index=pd.date_range("2024-01-01", periods=7, freq="D"),
    )
    signals = create_pairs_signals(prices, PairsTradingConfig(lookback=5, entry_z=1.0, exit_z=0.1))
    assert signals["target_position"].iloc[4] == 0.0
    assert signals["target_position"].iloc[5] == 1.0


def test_backtest_charges_cost_when_position_changes() -> None:
    signals = pd.DataFrame({"asset_a": [100, 100], "asset_b": [100, 100], "target_position": [0.0, 1.0]})
    results = run_pairs_backtest(
    signals,
    fee_bps=10,
    slippage_bps=0,
    half_spread_bps=0,
)
    assert results["cost"].iloc[1] == pytest.approx(0.001)
    assert results["equity"].iloc[1] == pytest.approx(0.999)

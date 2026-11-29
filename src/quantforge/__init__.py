"""QuantForge systematic trading research platform."""

from quantforge.backtest.engine import run_pairs_backtest
from quantforge.strategies.pairs_trading import PairsTradingConfig, create_pairs_signals

__all__ = ["PairsTradingConfig", "create_pairs_signals", "run_pairs_backtest"]

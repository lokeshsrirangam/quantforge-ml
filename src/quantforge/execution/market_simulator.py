"""Deterministic top-of-book market-order replay for research.

This is a Level-1 execution approximation. It does not model queue position,
market impact, hidden liquidity, cancellations, or exchange matching rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True, slots=True)
class TopOfBook:
    """One timestamped best-bid/best-ask snapshot; timestamps are integer ns."""

    symbol: str
    timestamp_ns: int
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("symbol must not be empty")
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        values = (self.bid_price, self.ask_price, self.bid_size, self.ask_size)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("prices and sizes must be finite")
        if self.bid_price <= 0 or self.ask_price <= 0:
            raise ValueError("prices must be positive")
        if self.ask_price < self.bid_price:
            raise ValueError("ask_price must be greater than or equal to bid_price")
        if self.bid_size < 0 or self.ask_size < 0:
            raise ValueError("sizes must be non-negative")


@dataclass(frozen=True, slots=True)
class MarketOrder:
    """A marketable order submitted on the same clock as quote timestamps."""

    symbol: str
    side: Side
    quantity: float
    submitted_ns: int

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("symbol must not be empty")
        if not isinstance(self.side, Side):
            raise ValueError("side must be Side.BUY or Side.SELL")
        if not math.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError("quantity must be finite and positive")
        if self.submitted_ns < 0:
            raise ValueError("submitted_ns must be non-negative")


@dataclass(frozen=True, slots=True)
class SimulatedFill:
    symbol: str
    side: Side
    requested_quantity: float
    filled_quantity: float
    fill_price: float | None
    fee: float
    submitted_ns: int
    arrival_ns: int
    quote_timestamp_ns: int | None
    status: str


def simulate_market_order(
    order: MarketOrder,
    quotes: Iterable[TopOfBook],
    *,
    latency_ns: int = 0,
    fee_bps: float = 0.0,
    max_quote_age_ns: int = 1_000_000,
) -> SimulatedFill:
    """Fill against the latest eligible L1 quote at simulated exchange arrival.

    Fills are capped at displayed size. A partial fill is reported as such;
    this function does not sweep deeper levels or assume queue priority.
    """

    if latency_ns < 0 or max_quote_age_ns < 0:
        raise ValueError("latency and quote age must be non-negative")
    if not math.isfinite(fee_bps) or fee_bps < 0:
        raise ValueError("fee_bps must be finite and non-negative")

    arrival_ns = order.submitted_ns + latency_ns
    latest: TopOfBook | None = None
    previous_timestamp = -1
    for quote in quotes:
        if quote.timestamp_ns < previous_timestamp:
            raise ValueError("quotes must be ordered by timestamp")
        previous_timestamp = quote.timestamp_ns
        if quote.symbol == order.symbol and quote.timestamp_ns <= arrival_ns:
            latest = quote

    if latest is None:
        return SimulatedFill(
            order.symbol, order.side, order.quantity, 0.0, None, 0.0,
            order.submitted_ns, arrival_ns, None, "no_quote",
        )

    age_ns = arrival_ns - latest.timestamp_ns
    if age_ns > max_quote_age_ns:
        return SimulatedFill(
            order.symbol, order.side, order.quantity, 0.0, None, 0.0,
            order.submitted_ns, arrival_ns, latest.timestamp_ns, "stale_quote",
        )

    available = latest.ask_size if order.side is Side.BUY else latest.bid_size
    quantity = min(order.quantity, available)
    if quantity <= 0:
        return SimulatedFill(
            order.symbol, order.side, order.quantity, 0.0, None, 0.0,
            order.submitted_ns, arrival_ns, latest.timestamp_ns, "no_liquidity",
        )

    price = latest.ask_price if order.side is Side.BUY else latest.bid_price
    fee = quantity * price * fee_bps / 10_000.0
    status = "filled" if quantity == order.quantity else "partial"
    return SimulatedFill(
        order.symbol, order.side, order.quantity, quantity, price, fee,
        order.submitted_ns, arrival_ns, latest.timestamp_ns, status,
    )

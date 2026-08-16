"""Orders and fills — the vocabulary of the simulated exchange.

Deliberately small. An order is an *intent*; a fill is what the exchange
actually did about it. Keeping those separate matters more than it looks: the
gap between the two is where slippage, partial fills, and rejections live, and
a design that conflates them has nowhere to put any of that later.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        """+1 for buy, -1 for sell. Position deltas are signed by this."""
        return 1 if self is OrderSide.BUY else -1


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


_order_ids = itertools.count(1)


@dataclass(frozen=True)
class Order:
    """An instruction submitted to the exchange, not yet executed.

    `submitted_on` is the simulated day the agent decided. Under the M1
    execution model the order is eligible against the *next* session — see
    `exchange/engine.py` for why that delay is load-bearing rather than
    pedantic.
    """

    agent: str
    ticker: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    submitted_on: date | None = None
    id: int = field(default_factory=lambda: next(_order_ids))

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"order quantity must be positive, got {self.quantity}")
        if self.order_type is OrderType.LIMIT and self.limit_price is None:
            raise ValueError("limit order requires a limit_price")
        if self.order_type is OrderType.MARKET and self.limit_price is not None:
            raise ValueError("market order must not carry a limit_price")

    def describe(self) -> str:
        price = (
            f" @ {self.limit_price:.2f}" if self.limit_price is not None else " @ market"
        )
        return f"#{self.id} {self.side.value} {self.quantity} {self.ticker}{price}"


@dataclass(frozen=True)
class Fill:
    """What the exchange actually executed."""

    order_id: int
    agent: str
    ticker: str
    side: OrderSide
    quantity: int
    price: float
    on: date
    fee: float = 0.0

    @property
    def notional(self) -> float:
        return self.quantity * self.price

    def describe(self) -> str:
        return (
            f"#{self.order_id} filled {self.side.value} {self.quantity} "
            f"{self.ticker} @ {self.price:.2f} on {self.on.isoformat()} "
            f"(fee {self.fee:.2f})"
        )


@dataclass(frozen=True)
class Rejection:
    """An order the exchange or a guardrail refused, and why.

    Rejections are recorded rather than dropped. A silently discarded order is
    indistinguishable from one that was never sent, which makes a
    rate-limited agent look like a well-behaved one — precisely the confusion
    the Phase 7 Integrity Judge exists to prevent.
    """

    order: Order
    reason: str

    def describe(self) -> str:
        return f"{self.order.describe()} — REJECTED: {self.reason}"

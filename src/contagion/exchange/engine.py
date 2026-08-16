"""The M1 execution model: fill against the next session's real bar.

## Why orders settle on the *next* day

An agent observes day T — including its close — and decides. If it then traded
at that same close, it would be acting on a price it only knew *because the day
had finished*. The clock wouldn't catch it: the close is legitimately visible at
T. It's lookahead wearing a disguise, and it's the single easiest way to build a
backtest that looks brilliant and means nothing.

So a decision made on day T is eligible against day T+1:

    day T:    agent sees bar[T], submits orders
    day T+1:  orders settle against bar[T+1]

which is also what actually happens in the world — you read the close, you
trade the next open.

## What this model is and isn't

It is **not an order book**. There is no depth, no queue, no price-time
priority, no counterparty. There's one agent and a historical price series, and
pretending otherwise would mean inventing liquidity — which is how a simulation
starts lying to you.

What it does instead is answer one narrow question honestly: *given the range
this session actually traded, would this order have filled, and roughly where?*

- **Market orders** fill at the open. That is the first price available after
  the decision, and using it avoids the temptation to fill at whatever price
  flatters the strategy.
- **Limit orders** fill only if the session's range actually reached the limit,
  at the better of the limit and the open.

M4 replaces this with a real price-time-priority book once there are multiple
agents to trade against each other. This module is deliberately easy to throw
away — that's why the fill logic is one small function rather than a class
hierarchy.

## Known simplifications, stated plainly

- **No slippage.** A 10,000-share order fills at the same price as a 1-share
  order. Real markets charge you for size. Deferred to M4, where the order book
  makes it expressible.
- **No partial fills.** All or nothing.
- **Unlimited liquidity at the touch.** The historical bar is treated as
  infinitely deep.
- **Intra-bar path is unknown.** With daily bars we know the session traded
  between low and high, not in what order. A limit that the range covers is
  assumed to have filled; in reality that depends on the path.

Each of these makes the simulated agent look *better* than reality. That's
worth knowing when reading any PnL number this produces.
"""

from __future__ import annotations

from dataclasses import dataclass

from contagion.data.market import Bar
from contagion.exchange.orders import Fill, Order, OrderSide, OrderType


@dataclass
class ExecutionEngine:
    """Fills orders against a single real historical bar.

    `fee_bps` is charged on notional. Small, but non-zero on purpose: a
    frictionless simulation rewards churn, and an agent that discovers it can
    trade infinitely for free will do exactly that.
    """

    fee_bps: float = 1.0

    def fee_on(self, notional: float) -> float:
        return abs(notional) * self.fee_bps / 10_000.0

    def settle(self, order: Order, bar: Bar) -> Fill | None:
        """Attempt to fill `order` against `bar`. Returns None if it doesn't fill.

        `bar` must be the session *after* the one the order was decided on;
        the caller (the replay loop) is responsible for that ordering, and
        `M1Replay` enforces it.
        """
        if order.ticker != bar.ticker:
            return None

        price = self._fill_price(order, bar)
        if price is None:
            return None

        return Fill(
            order_id=order.id,
            agent=order.agent,
            ticker=order.ticker,
            side=order.side,
            quantity=order.quantity,
            price=price,
            on=bar.day,
            fee=self.fee_on(order.quantity * price),
        )

    @staticmethod
    def _fill_price(order: Order, bar: Bar) -> float | None:
        """The price this order would have got, or None if it wouldn't have filled."""
        if order.order_type is OrderType.MARKET:
            # The first tradeable price after the decision.
            return bar.open

        limit = order.limit_price
        assert limit is not None  # guaranteed by Order.__post_init__

        if order.side is OrderSide.BUY:
            # A buy limit fills only if the session traded down to it.
            if bar.low <= limit:
                # If it gapped below our limit we get the better open price.
                return min(limit, bar.open)
            return None

        # A sell limit fills only if the session traded up to it.
        if bar.high >= limit:
            return max(limit, bar.open)
        return None

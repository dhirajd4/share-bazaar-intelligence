"""The Momentum archetype — M1's solo trader.

Translates a `DayRead` into orders. The interesting part isn't the arithmetic;
it's the *target-position* framing:

    target = f(read)
    delta  = target - current_position
    orders = [] if delta == 0 else [one order for delta]

An agent that reasons in deltas ("buy 100") drifts, because it has no idea where
it actually is — miss a fill and every later decision is wrong by that amount.
An agent that reasons in targets ("be long 400") is self-correcting: a missed
fill is repaired by the next tick's delta automatically.

It also caps trading naturally. If today's read implies the position you already
hold, the correct number of orders is zero — and that matters, because an agent
that trades on every tick regardless of whether its view changed is generating
turnover, fees, and (in Phase 7) integrity flags for no reason.
"""

from __future__ import annotations

from dataclasses import dataclass

from contagion.agents.base import Brain, Observation
from contagion.exchange.orders import Order, OrderSide, OrderType
from contagion.llm.schemas import DayRead, Side


@dataclass
class MomentumAgent:
    """Trades continuation, sized by the brain's conviction."""

    brain: Brain
    name: str = "momentum"
    ticker: str = "SPY"
    max_position: int = 5_000

    # Below this, a change isn't worth the fee. Without it the agent churns
    # single shares every time conviction moves a rounding error.
    min_trade_size: int = 25

    # Set by decide(), read by the replay loop for the trace.
    last_read: DayRead | None = None

    def target_position(self, read: DayRead, price: float) -> int:
        """Position implied by this read, in shares.

        `size_pct` is conviction as a percentage of the maximum allowed
        position — not of capital. Sizing off capital would silently lever up
        as equity grew, which is a different strategy than the one described.
        """
        if read.side is Side.FLAT:
            return 0
        shares = int(self.max_position * read.size_pct / 100.0)
        return shares if read.side is Side.LONG else -shares

    def decide(self, observation: Observation) -> list[Order]:
        """Return the orders needed to move from current position to target."""
        read = self.brain.read(observation)
        self.last_read = read

        target = self.target_position(read, observation.bar.close)
        delta = target - observation.position

        if abs(delta) < self.min_trade_size:
            return []

        return [
            Order(
                agent=self.name,
                ticker=self.ticker,
                side=OrderSide.BUY if delta > 0 else OrderSide.SELL,
                quantity=abs(delta),
                order_type=OrderType.MARKET,
                submitted_on=observation.day,
            )
        ]

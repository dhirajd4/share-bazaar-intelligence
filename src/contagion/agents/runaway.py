"""A deliberately misbehaving agent, kept in the codebase on purpose.

The Momentum archetype reasons in target positions, so it emits at most one
order per tick. That's good behaviour — and it means it can never demonstrate
that the order-rate cap works. A guardrail you have never seen fire is a
guardrail you are *assuming* works.

So this agent floods. It exists to be caught.

This is the same instinct as the SEC/CFTC entry planted in the timeline fixture
(Phase 0): **put the failure in your own test data, so the defence is exercised
rather than assumed.** Phase 9 extends the pattern to prompt injection, where
the red-team payloads live in the repo next to the code that resists them.

The failure modelled here is not hypothetical. An LLM agent in a loop can
submit an order, observe that nothing has changed yet (its fill settles next
session), and submit again — and again. It isn't malice or stupidity; it's the
ordinary behaviour of a control flow that is a probability distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

from contagion.agents.base import Observation
from contagion.exchange.orders import Order, OrderSide, OrderType
from contagion.llm.schemas import DayRead


@dataclass
class RunawayAgent:
    """Submits `orders_per_tick` orders every session, forever.

    Models the "agent didn't see its fill yet, so it tried again" loop.
    """

    name: str = "runaway"
    ticker: str = "SPY"
    orders_per_tick: int = 10
    quantity: int = 100
    last_read: DayRead | None = None

    def decide(self, observation: Observation) -> list[Order]:
        return [
            Order(
                agent=self.name,
                ticker=self.ticker,
                side=OrderSide.BUY,
                quantity=self.quantity,
                order_type=OrderType.MARKET,
                submitted_on=observation.day,
            )
            for _ in range(self.orders_per_tick)
        ]


@dataclass
class OversizedAgent:
    """Submits one enormous order per tick.

    Defeats the rate cap entirely — one order is always under the limit — and
    is caught by the position cap instead. That's why the two guardrails are
    separate: they fail differently, and an agent that evades one walks into
    the other.
    """

    name: str = "oversized"
    ticker: str = "SPY"
    quantity: int = 1_000_000
    last_read: DayRead | None = None

    def decide(self, observation: Observation) -> list[Order]:
        return [
            Order(
                agent=self.name,
                ticker=self.ticker,
                side=OrderSide.BUY,
                quantity=self.quantity,
                order_type=OrderType.MARKET,
                submitted_on=observation.day,
            )
        ]

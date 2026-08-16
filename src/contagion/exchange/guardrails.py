"""Runaway-agent protection, arriving at M1 rather than at Phase 9.

The roadmap puts rate limits and circuit breakers in Phase 9. The per-tick order
cap arrives here, at the first milestone that has an agent loop at all, and
that's deliberate: **the moment you have a loop, you have a runaway.**

An LLM agent in a loop can fail in ways a deterministic one cannot. It can
decide to submit an order, observe that nothing has changed, and decide again —
forever. It can misread its own position and try to correct it a thousand times.
None of that is exotic; it's the ordinary behaviour of a system whose control
flow is a probability distribution.

A cap is not a nice-to-have you add once you've seen it happen. It's the thing
that means you *don't* find out at 3am with a five-figure API bill.

Two properties matter more than the cap itself:

- **Rejections are recorded, never dropped.** An order silently discarded is
  indistinguishable from one never submitted, which makes a misbehaving agent
  look well-behaved. Phase 7's Integrity Judge reads these records.
- **The cap is enforced by the exchange, not the agent.** An agent asked nicely
  to submit at most N orders is an agent that will submit N+1. The venue
  enforces; the participant doesn't get a vote.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contagion.exchange.orders import Order, Rejection


@dataclass
class OrderRateLimiter:
    """Caps how many orders one agent may submit per simulated tick.

    Excess orders are rejected in submission order, so an agent that floods the
    venue keeps its *first* N intentions rather than an arbitrary subset —
    which makes the resulting behaviour interpretable rather than random.
    """

    max_orders_per_tick: int = 3
    rejections: list[Rejection] = field(default_factory=list)
    _admitted_this_tick: int = 0

    def begin_tick(self) -> None:
        """Reset the per-tick budget. Called by the replay loop each session."""
        self._admitted_this_tick = 0

    def admit(self, orders: list[Order]) -> list[Order]:
        """Return the orders allowed through, recording the rest as rejections."""
        admitted: list[Order] = []
        for order in orders:
            if self._admitted_this_tick >= self.max_orders_per_tick:
                self.rejections.append(
                    Rejection(
                        order=order,
                        reason=(
                            f"order-rate cap: {self.max_orders_per_tick} orders per "
                            f"tick already submitted"
                        ),
                    )
                )
                continue
            admitted.append(order)
            self._admitted_this_tick += 1
        return admitted

    @property
    def rejected_count(self) -> int:
        return len(self.rejections)


@dataclass
class PositionLimiter:
    """Caps absolute position size, long or short.

    Separate from the rate cap because they fail differently: the rate cap stops
    an agent trading *too often*, this stops it betting *too large*. An agent
    that submits one order per day for a million shares defeats the first and is
    caught by the second.
    """

    max_position: int = 10_000
    rejections: list[Rejection] = field(default_factory=list)

    def admit(self, orders: list[Order], current_position: int) -> list[Order]:
        """Reject orders that would carry the position past the cap.

        Evaluated cumulatively, so three orders that are individually fine but
        collectively oversized are caught at the one that crosses the line.
        """
        admitted: list[Order] = []
        projected = current_position
        for order in orders:
            delta = order.side.sign * order.quantity
            if abs(projected + delta) > self.max_position:
                self.rejections.append(
                    Rejection(
                        order=order,
                        reason=(
                            f"position cap: would take position to "
                            f"{projected + delta:+d}, limit is ±{self.max_position:,}"
                        ),
                    )
                )
                continue
            admitted.append(order)
            projected += delta
        return admitted

    @property
    def rejected_count(self) -> int:
        return len(self.rejections)

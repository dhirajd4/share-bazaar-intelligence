"""M1 — "One agent, one order book".

The Momentum archetype trades solo against a real historical price series,
through the bar-fill execution model, with a hard per-tick order-rate cap.

**Done when:** the agent can't submit more than N orders per simulated tick, and
the replay stops cleanly at the end of the window.

## The loop, and why it's ordered this way

    for each simulated day T:
        1. settle orders submitted on T-1, against bar[T]
        2. build the observation from clock-filtered accessors
        3. agent decides -> orders
        4. guardrails admit or reject
        5. hold admitted orders for T+1
        6. advance the clock

Step 1 comes before step 3 on purpose. The agent must see the consequences of
its previous decision — its actual filled position — before making the next one.
Deciding first and settling afterwards would have the agent reasoning about a
position it doesn't hold yet, and the resulting drift is invisible in the
output.

Step 5 is the execution delay described in `exchange/engine.py`: a decision made
on day T cannot touch day T's prices, because the agent only reached that
decision by seeing day T finish.

## Stopping cleanly

At the end of the window the loop cancels every outstanding order and marks the
book to the final close. It does **not** silently flatten the position: an agent
that ends long is *reported* as ending long. Auto-flattening would hide whether
the strategy knew how to exit, which is exactly the thing worth knowing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from contagion.agents.base import Agent, Observation
from contagion.agents.brains import LLMBrain, RuleBrain
from contagion.agents.momentum import MomentumAgent
from contagion.clock import SimClock
from contagion.data.market import MarketData
from contagion.data.timeline import TimelineData
from contagion.exchange.engine import ExecutionEngine
from contagion.exchange.guardrails import OrderRateLimiter, PositionLimiter
from contagion.exchange.ledger import Ledger
from contagion.exchange.orders import Fill, Order, Rejection
from contagion.llm.client import LLMClient
from contagion.llm.schemas import DayRead


@dataclass
class TickTrace:
    """What happened on one simulated day. The unit Phase 8 will visualise."""

    day: date
    close: float
    read: DayRead | None
    submitted: list[Order]
    rejected: list[Rejection]
    fills: list[Fill]
    position: int
    equity: float

    def describe(self) -> str:
        bits = [
            f"{self.day.isoformat()}  close {self.close:7.2f}  "
            f"pos {self.position:+6d}  equity {self.equity:12,.2f}"
        ]
        if self.read:
            bits.append(
                f"  read: {self.read.side.value:<5} {self.read.size_pct:5.1f}% "
                f"(conf {self.read.confidence:.2f}, stress {self.read.stress_score:.2f})"
            )
        for fill in self.fills:
            bits.append(f"  fill: {fill.describe()}")
        for rejection in self.rejected:
            bits.append(f"  {rejection.describe()}")
        return "\n".join(bits)


@dataclass
class M1Result:
    """The outcome of one replay."""

    ticker: str
    start: date
    end: date
    ledger: Ledger
    traces: list[TickTrace] = field(default_factory=list)
    cancelled_at_end: list[Order] = field(default_factory=list)
    final_close: float = 0.0
    rate_rejections: int = 0
    position_rejections: int = 0

    @property
    def ticks(self) -> int:
        return len(self.traces)

    def describe(self, verbose: bool = False) -> str:
        lines = [
            f"=== M1: {self.ledger.agent} on {self.ticker} ===",
            f"{self.start.isoformat()} -> {self.end.isoformat()}  ({self.ticks} sessions)",
            "",
        ]
        if verbose:
            lines.extend(t.describe() for t in self.traces)
            lines.append("")

        lines += [
            self.ledger.describe(self.final_close),
            "",
            f"  turnover        {self.ledger.turnover:,.2f}",
            f"  rejected orders {self.rate_rejections} rate-capped, "
            f"{self.position_rejections} position-capped",
            f"  cancelled at end {len(self.cancelled_at_end)}",
        ]
        return "\n".join(lines)


def run(
    *,
    ticker: str = "SPY",
    start: date = date(2010, 4, 12),
    end: date = date(2010, 5, 28),
    max_orders_per_tick: int = 3,
    max_position: int = 5_000,
    initial_cash: float = 1_000_000.0,
    fee_bps: float = 1.0,
    lookback: int = 5,
    offline: bool = True,
    llm: LLMClient | None = None,
    agent: Agent | None = None,
) -> M1Result:
    """Replay the window, one agent, one instrument.

    `offline=True` drives the loop with the deterministic `RuleBrain`; otherwise
    each tick makes one model call via `LLMBrain`. Nothing else differs — which
    is the point of the brain split.

    `agent` overrides the default Momentum archetype. Used by the guardrail
    demos to drive the loop with a deliberately misbehaving agent — the venue
    must not care who is submitting.
    """
    clock = SimClock.over(start=start, end=end, step=timedelta(days=1))
    market = MarketData.from_fixture(clock)
    timeline = TimelineData.from_fixture(clock)

    if agent is None:
        brain = RuleBrain() if offline else LLMBrain(client=llm or LLMClient())
        agent = MomentumAgent(brain=brain, ticker=ticker, max_position=max_position)

    engine = ExecutionEngine(fee_bps=fee_bps)
    ledger = Ledger(agent=agent.name, initial_cash=initial_cash)
    rate_limiter = OrderRateLimiter(max_orders_per_tick=max_orders_per_tick)
    position_limiter = PositionLimiter(max_position=max_position)

    result = M1Result(ticker=ticker, start=start, end=end, ledger=ledger)
    pending: list[Order] = []
    last_close = 0.0

    for now in clock.ticks():
        day = now.date()
        try:
            bar = market.bar_on(ticker, day)
        except KeyError:
            # Weekend or market holiday: no session, nothing settles, no decision.
            # Orders stay pending for the next real session.
            continue

        last_close = bar.close

        # 1. Settle yesterday's decisions against today's session.
        fills: list[Fill] = []
        for order in pending:
            fill = engine.settle(order, bar)
            if fill is not None:
                ledger.apply(fill)
                fills.append(fill)
        pending = []

        # 2. Observe — every field comes from a clock-filtered accessor.
        equity = ledger.equity(bar.close)
        observation = Observation(
            day=day,
            ticker=ticker,
            bar=bar,
            history=[b for b in market.history(ticker, lookback=lookback + 1) if b.day < day],
            news=timeline.visible(lookback_days=30),
            position=ledger.position,
            cash=ledger.cash,
            equity=equity,
        )

        # 3-4. Decide, then let the venue decide what it will accept.
        rate_limiter.begin_tick()
        requested = agent.decide(observation)
        admitted = position_limiter.admit(
            rate_limiter.admit(requested), ledger.position
        )

        rejected_now = [
            r for r in rate_limiter.rejections + position_limiter.rejections
            if r.order in requested
        ]

        # 5. Hold for the next session.
        pending = admitted

        result.traces.append(
            TickTrace(
                day=day,
                close=bar.close,
                read=agent.last_read,
                submitted=admitted,
                rejected=rejected_now,
                fills=fills,
                position=ledger.position,
                equity=equity,
            )
        )

    # 6. Clean stop: nothing executes after the window closes.
    result.cancelled_at_end = pending
    result.final_close = last_close
    result.rate_rejections = rate_limiter.rejected_count
    result.position_rejections = position_limiter.rejected_count
    return result

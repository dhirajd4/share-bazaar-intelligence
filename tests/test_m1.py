"""Tests for milestone M1.

M1's done-criterion has two halves, and both are asserted here:

  1. the agent can't submit more than N orders per simulated tick
  2. the replay stops cleanly at the end of the window

Plus the thing that would silently invalidate everything: the execution delay.
An order decided on day T must not fill at day T's prices.
"""

from datetime import date

import pytest

from contagion.agents.brains import RuleBrain
from contagion.agents.momentum import MomentumAgent
from contagion.agents.runaway import OversizedAgent, RunawayAgent
from contagion.llm.schemas import DayRead, Sentiment, Side
from contagion.milestones import m1

START, END = date(2010, 4, 12), date(2010, 5, 28)


@pytest.fixture(scope="module")
def replay():
    return m1.run(start=START, end=END, offline=True)


# --- done-criterion 1: the rate cap holds ------------------------------------


def test_rate_cap_holds_against_a_flooding_agent():
    """The Momentum agent emits one order per tick, so it cannot test this."""
    result = m1.run(
        start=START, end=END, agent=RunawayAgent(orders_per_tick=10),
        max_orders_per_tick=3,
    )
    assert result.rate_rejections > 0, "the cap must actually fire"
    for trace in result.traces:
        assert len(trace.submitted) <= 3, f"{trace.day}: cap breached"


def test_rate_cap_of_one_admits_exactly_one():
    result = m1.run(
        start=START, end=END, agent=RunawayAgent(orders_per_tick=5),
        max_orders_per_tick=1,
    )
    assert all(len(t.submitted) <= 1 for t in result.traces)


def test_position_cap_holds_against_an_oversized_agent():
    """One giant order slips under the rate cap; the position cap stops it."""
    result = m1.run(start=START, end=END, agent=OversizedAgent(), max_position=5_000)
    assert result.position_rejections > 0
    assert abs(result.ledger.position) <= 5_000


def test_rejected_orders_are_recorded_not_dropped():
    """A silently discarded order makes a misbehaving agent look well-behaved."""
    result = m1.run(
        start=START, end=END, agent=RunawayAgent(orders_per_tick=10),
        max_orders_per_tick=2,
    )
    wanted = result.ticks * 10
    accounted = (
        sum(len(t.submitted) for t in result.traces)
        + result.rate_rejections
        + result.position_rejections
    )
    assert accounted == wanted, "every order must be admitted or explicitly rejected"


# --- done-criterion 2: it stops cleanly --------------------------------------


def test_replay_terminates_and_covers_the_window(replay):
    assert replay.ticks > 0
    assert replay.traces[0].day >= START
    assert replay.traces[-1].day <= END


def test_no_orders_execute_after_the_window(replay):
    """Orders left pending at the end are cancelled, not filled into the void."""
    for order in replay.cancelled_at_end:
        assert order.submitted_on <= END
    assert all(f.on <= END for f in replay.ledger.fills)


def test_final_mark_is_the_last_visible_close(replay):
    assert replay.final_close == replay.traces[-1].close


# --- the execution delay -----------------------------------------------------


def test_orders_fill_on_a_later_session_than_they_were_decided(replay):
    """The whole point: a decision made on day T cannot touch day T's prices."""
    submitted_on = {}
    for trace in replay.traces:
        for order in trace.submitted:
            submitted_on[order.id] = trace.day

    checked = 0
    for fill in replay.ledger.fills:
        if fill.order_id in submitted_on:
            assert fill.on > submitted_on[fill.order_id], (
                f"order {fill.order_id} decided {submitted_on[fill.order_id]} "
                f"filled same-or-earlier session {fill.on}"
            )
            checked += 1
    assert checked > 0, "expected at least one fill to verify"


# --- the ledger stays consistent through a whole replay ----------------------


def test_equity_identity_holds_after_a_full_replay(replay):
    ledger, mark = replay.ledger, replay.final_close
    assert ledger.total_pnl(mark) == pytest.approx(
        ledger.realized_pnl + ledger.unrealized_pnl(mark)
    )


def test_fees_were_actually_charged(replay):
    assert replay.ledger.fees_paid > 0, "a frictionless sim rewards churn"


def test_position_never_breaches_the_cap(replay):
    for trace in replay.traces:
        assert abs(trace.position) <= 5_000


# --- the agent translates reads into orders sanely ---------------------------


def read(side: Side, size: float) -> DayRead:
    return DayRead(
        sentiment=Sentiment.NEUTRAL, confidence=0.5, side=side, size_pct=size,
        stress_score=0.1, reasoning="test", evidence=["test"],
    )


def test_flat_read_targets_zero():
    agent = MomentumAgent(brain=RuleBrain(), max_position=1000)
    assert agent.target_position(read(Side.FLAT, 0), 100.0) == 0


def test_long_and_short_targets_are_signed():
    agent = MomentumAgent(brain=RuleBrain(), max_position=1000)
    assert agent.target_position(read(Side.LONG, 50), 100.0) == 500
    assert agent.target_position(read(Side.SHORT, 50), 100.0) == -500


def test_target_position_framing_is_self_correcting():
    """Holding the target already means no order — not another one."""
    from contagion.agents.base import Observation
    from contagion.data.market import Bar

    class FixedBrain:
        name = "fixed"

        def read(self, _observation):
            return read(Side.LONG, 50)

    agent = MomentumAgent(brain=FixedBrain(), max_position=1000)
    bar = Bar("SPY", date(2010, 5, 6), 100, 101, 99, 100, 1_000_000)
    at_target = Observation(
        day=date(2010, 5, 6), ticker="SPY", bar=bar, history=[], news=[],
        position=500, cash=0.0, equity=0.0,
    )
    assert agent.decide(at_target) == [], "already at target — nothing to do"

    off_target = Observation(
        day=date(2010, 5, 6), ticker="SPY", bar=bar, history=[], news=[],
        position=0, cash=0.0, equity=0.0,
    )
    orders = agent.decide(off_target)
    assert len(orders) == 1 and orders[0].quantity == 500


def test_rule_brain_stands_aside_when_the_tape_is_disorderly():
    """A >4% range is not a clean trend to follow, whatever its direction."""
    from contagion.agents.base import Observation
    from contagion.data.market import Bar

    crash = Bar("SPY", date(2010, 5, 6), 116.26, 117.0, 105.0, 112.94, 647_356_600)
    history = [
        Bar("SPY", date(2010, 5, d), 120, 121, 119, 120 - d, 1_000_000)
        for d in (3, 4, 5)
    ]
    view = RuleBrain().read(
        Observation(day=date(2010, 5, 6), ticker="SPY", bar=crash, history=history,
                    news=[], position=0, cash=0.0, equity=0.0)
    )
    assert view.side is Side.FLAT
    assert view.stress_score > 0.5

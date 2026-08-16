"""Tests for orders, execution, the ledger, and the guardrails.

The ledger tests are the fussiest here, deliberately. An accounting bug doesn't
crash — it silently corrupts every leaderboard number in Phase 7, and by then
you'd be debugging a tournament rather than a spreadsheet.
"""

from datetime import date

import pytest

from contagion.data.market import Bar
from contagion.exchange.engine import ExecutionEngine
from contagion.exchange.guardrails import OrderRateLimiter, PositionLimiter
from contagion.exchange.ledger import Ledger
from contagion.exchange.orders import Fill, Order, OrderSide, OrderType

DAY = date(2010, 5, 6)


def bar(open_=100.0, high=110.0, low=90.0, close=105.0, volume=1_000_000) -> Bar:
    return Bar("SPY", DAY, open_, high, low, close, volume)


def order(side=OrderSide.BUY, qty=100, kind=OrderType.MARKET, limit=None) -> Order:
    return Order(
        agent="test", ticker="SPY", side=side, quantity=qty,
        order_type=kind, limit_price=limit,
    )


# --- orders validate themselves ---------------------------------------------


def test_order_rejects_non_positive_quantity():
    with pytest.raises(ValueError, match="must be positive"):
        Order(agent="t", ticker="SPY", side=OrderSide.BUY, quantity=0)


def test_limit_order_requires_a_price():
    with pytest.raises(ValueError, match="requires a limit_price"):
        Order(agent="t", ticker="SPY", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT)


def test_market_order_rejects_a_price():
    with pytest.raises(ValueError, match="must not carry a limit_price"):
        Order(agent="t", ticker="SPY", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.MARKET, limit_price=99.0)


# --- execution ---------------------------------------------------------------


def test_market_order_fills_at_the_open():
    """The open is the first price available after the decision was made."""
    fill = ExecutionEngine(fee_bps=0).settle(order(), bar(open_=100.0))
    assert fill is not None
    assert fill.price == 100.0


def test_buy_limit_fills_only_if_the_session_traded_down_to_it():
    engine = ExecutionEngine(fee_bps=0)
    reachable = order(kind=OrderType.LIMIT, limit=95.0)
    assert engine.settle(reachable, bar(low=90.0)) is not None

    unreachable = order(kind=OrderType.LIMIT, limit=85.0)
    assert engine.settle(unreachable, bar(low=90.0)) is None


def test_sell_limit_fills_only_if_the_session_traded_up_to_it():
    engine = ExecutionEngine(fee_bps=0)
    reachable = order(side=OrderSide.SELL, kind=OrderType.LIMIT, limit=105.0)
    assert engine.settle(reachable, bar(high=110.0)) is not None

    unreachable = order(side=OrderSide.SELL, kind=OrderType.LIMIT, limit=115.0)
    assert engine.settle(unreachable, bar(high=110.0)) is None


def test_gap_through_a_buy_limit_gives_the_better_open_price():
    """If it opened below our limit we shouldn't be charged the limit."""
    fill = ExecutionEngine(fee_bps=0).settle(
        order(kind=OrderType.LIMIT, limit=95.0), bar(open_=90.0, low=88.0)
    )
    assert fill.price == 90.0


def test_fee_is_charged_on_notional():
    fill = ExecutionEngine(fee_bps=10.0).settle(order(qty=100), bar(open_=100.0))
    assert fill.fee == pytest.approx(100 * 100.0 * 10 / 10_000)


def test_order_for_another_ticker_does_not_fill():
    o = Order(agent="t", ticker="QQQ", side=OrderSide.BUY, quantity=10)
    assert ExecutionEngine().settle(o, bar()) is None


# --- ledger ------------------------------------------------------------------


def fill_of(side, qty, price, fee=0.0) -> Fill:
    return Fill(1, "test", "SPY", side, qty, price, DAY, fee)


def test_buy_moves_cash_and_position():
    ledger = Ledger("a", initial_cash=100_000)
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    assert ledger.position == 100
    assert ledger.cash == 95_000
    assert ledger.avg_price == 50.0


def test_equity_identity_holds():
    """equity - initial_cash == realized + unrealized. Non-negotiable."""
    ledger = Ledger("a", initial_cash=100_000)
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0, fee=5.0))
    ledger.apply(fill_of(OrderSide.BUY, 100, 60.0, fee=6.0))
    ledger.apply(fill_of(OrderSide.SELL, 50, 70.0, fee=3.5))
    mark = 65.0
    assert ledger.total_pnl(mark) == pytest.approx(
        ledger.realized_pnl + ledger.unrealized_pnl(mark)
    )


def test_average_cost_is_weighted():
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    ledger.apply(fill_of(OrderSide.BUY, 300, 70.0))
    assert ledger.avg_price == pytest.approx((100 * 50 + 300 * 70) / 400)


def test_selling_a_long_realizes_pnl():
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    ledger.apply(fill_of(OrderSide.SELL, 40, 60.0))
    assert ledger.realized_pnl == pytest.approx(40 * 10.0)
    assert ledger.position == 60
    assert ledger.avg_price == pytest.approx(50.0), "partial exit shouldn't move avg cost"


def test_short_then_cover_realizes_correctly():
    """Shorts profit when the price falls — the sign is easy to get backwards."""
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.SELL, 100, 60.0))
    assert ledger.position == -100
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    assert ledger.realized_pnl == pytest.approx(100 * 10.0)
    assert ledger.position == 0
    assert ledger.avg_price == 0.0


def test_flipping_through_zero_opens_the_new_side_at_the_fill_price():
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    ledger.apply(fill_of(OrderSide.SELL, 300, 60.0))
    assert ledger.position == -200
    assert ledger.realized_pnl == pytest.approx(100 * 10.0)
    assert ledger.avg_price == pytest.approx(60.0)


def test_unrealized_is_zero_when_flat():
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    ledger.apply(fill_of(OrderSide.SELL, 100, 55.0))
    assert ledger.unrealized_pnl(999.0) == 0.0


def test_turnover_accumulates_notional():
    ledger = Ledger("a")
    ledger.apply(fill_of(OrderSide.BUY, 100, 50.0))
    ledger.apply(fill_of(OrderSide.SELL, 100, 60.0))
    assert ledger.turnover == pytest.approx(100 * 50 + 100 * 60)


# --- guardrails --------------------------------------------------------------


def test_rate_limiter_admits_up_to_the_cap():
    limiter = OrderRateLimiter(max_orders_per_tick=3)
    limiter.begin_tick()
    admitted = limiter.admit([order() for _ in range(10)])
    assert len(admitted) == 3
    assert limiter.rejected_count == 7


def test_rate_limiter_budget_resets_each_tick():
    limiter = OrderRateLimiter(max_orders_per_tick=2)
    limiter.begin_tick()
    limiter.admit([order() for _ in range(5)])
    limiter.begin_tick()
    assert len(limiter.admit([order() for _ in range(5)])) == 2


def test_rate_limiter_keeps_the_first_orders_not_a_random_subset():
    limiter = OrderRateLimiter(max_orders_per_tick=2)
    limiter.begin_tick()
    orders = [order(qty=q) for q in (10, 20, 30, 40)]
    admitted = limiter.admit(orders)
    assert [o.quantity for o in admitted] == [10, 20]


def test_rejections_are_recorded_with_a_reason():
    limiter = OrderRateLimiter(max_orders_per_tick=1)
    limiter.begin_tick()
    limiter.admit([order(), order()])
    assert "order-rate cap" in limiter.rejections[0].reason


def test_position_limiter_blocks_orders_that_would_breach_the_cap():
    limiter = PositionLimiter(max_position=500)
    admitted = limiter.admit([order(qty=1000)], current_position=0)
    assert admitted == []
    assert "position cap" in limiter.rejections[0].reason


def test_position_limiter_is_cumulative_across_a_tick():
    """Three individually-fine orders that are collectively oversized."""
    limiter = PositionLimiter(max_position=250)
    admitted = limiter.admit([order(qty=100) for _ in range(3)], current_position=0)
    assert len(admitted) == 2, "the third crosses the line"


def test_position_limiter_allows_reducing_an_oversized_position():
    """Selling down from a large position must not be blocked."""
    limiter = PositionLimiter(max_position=500)
    admitted = limiter.admit([order(side=OrderSide.SELL, qty=100)], current_position=500)
    assert len(admitted) == 1

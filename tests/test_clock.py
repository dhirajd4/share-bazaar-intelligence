"""Tests for the point-in-time clock.

These matter more than they look. The clock is the one component whose failure
is silent: a broken clock does not crash, it just makes every downstream number
quietly meaningless. So the tests here are deliberately paranoid.
"""

from datetime import date, datetime, timedelta, timezone

import pytest

from contagion.clock import LookaheadError, SimClock


def test_now_starts_at_start():
    clock = SimClock.over(date(2010, 5, 1), date(2010, 5, 10))
    assert clock.now().date() == date(2010, 5, 1)


def test_advance_moves_one_step():
    clock = SimClock.over(date(2010, 5, 1), date(2010, 5, 10))
    clock.advance()
    assert clock.now().date() == date(2010, 5, 2)


def test_advance_clamps_at_end():
    clock = SimClock.over(date(2010, 5, 1), date(2010, 5, 2), step=timedelta(days=5))
    clock.advance()
    assert clock.now().date() == date(2010, 5, 2)
    assert clock.exhausted


def test_advancing_past_end_raises():
    clock = SimClock.over(date(2010, 5, 1), date(2010, 5, 1))
    with pytest.raises(LookaheadError, match="already at end"):
        clock.advance()


def test_ticks_covers_window_inclusive():
    clock = SimClock.over(date(2010, 5, 1), date(2010, 5, 4))
    days = [t.date() for t in clock.ticks()]
    assert days == [
        date(2010, 5, 1),
        date(2010, 5, 2),
        date(2010, 5, 3),
        date(2010, 5, 4),
    ]


def test_today_is_visible_tomorrow_is_not():
    clock = SimClock.over(date(2010, 5, 6), date(2010, 5, 10))
    assert clock.is_visible(date(2010, 5, 6))
    assert clock.is_visible(date(2010, 5, 5))
    assert not clock.is_visible(date(2010, 5, 7))


def test_assert_visible_raises_on_future_with_useful_message():
    clock = SimClock.over(date(2010, 5, 6), date(2010, 5, 10))
    with pytest.raises(LookaheadError) as excinfo:
        clock.assert_visible(date(2010, 5, 7), what="SPY close")
    message = str(excinfo.value)
    assert "SPY close" in message
    assert "2010-05-07" in message
    assert "2010-05-06" in message


def test_naive_and_aware_datetimes_compare_correctly():
    """A naive/aware mixup would raise TypeError deep in a comparison."""
    clock = SimClock.over(date(2010, 5, 6), date(2010, 5, 10))
    naive = datetime(2010, 5, 6, 12, 0)
    aware = datetime(2010, 5, 6, 12, 0, tzinfo=timezone.utc)
    assert clock.is_visible(naive) is clock.is_visible(aware)


def test_backwards_window_rejected():
    with pytest.raises(ValueError, match="precedes start"):
        SimClock.over(date(2010, 5, 10), date(2010, 5, 1))


def test_non_positive_step_rejected():
    with pytest.raises(ValueError, match="step must be positive"):
        SimClock.over(date(2010, 5, 1), date(2010, 5, 10), step=timedelta(0))

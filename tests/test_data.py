"""Tests for the point-in-time-filtered data layer.

The invariant under test throughout: the data layer refuses the future. Not
"discourages", not "filters if asked nicely" — refuses.
"""

from datetime import date

import pytest

from contagion.clock import LookaheadError, SimClock
from contagion.data.market import MarketData
from contagion.data.timeline import TimelineData

CRASH = date(2010, 5, 6)


@pytest.fixture
def clock_on_crash_day():
    """A clock whose simulated present is the crash day itself."""
    clock = SimClock.over(start=date(2010, 4, 1), end=CRASH)
    while clock.now().date() < CRASH:
        clock.advance()
    return clock


@pytest.fixture
def market(clock_on_crash_day):
    return MarketData.from_fixture(clock_on_crash_day)


@pytest.fixture
def timeline(clock_on_crash_day):
    return TimelineData.from_fixture(clock_on_crash_day)


def test_crash_day_bar_is_real_data(market):
    """Guards against fixture corruption: 2010-05-06 has an unmistakable shape."""
    bar = market.bar_on("SPY", CRASH)
    assert bar.low < 106, "the Flash Crash low should be near 105"
    assert bar.range_pct > 9, "intraday range should exceed 9% of the open"
    assert bar.volume > 600_000_000, "volume was roughly 2x a normal session"


def test_future_bar_raises(market):
    with pytest.raises(LookaheadError):
        market.bar_on("SPY", date(2010, 5, 7))


def test_history_stops_at_the_present(market):
    history = market.history("SPY")
    assert history[-1].day <= CRASH
    assert all(bar.day <= CRASH for bar in history)


def test_history_lookback_returns_last_n(market):
    assert len(market.history("SPY", lookback=3)) == 3


def test_latest_is_the_crash_day(market):
    assert market.latest("SPY").day == CRASH


def test_timeline_hides_the_post_mortem(timeline):
    """The SEC/CFTC report (2010-09-30) must not be visible on the crash day."""
    visible = timeline.visible()
    assert len(timeline) > len(visible), "something should be withheld"
    assert all(entry.published <= CRASH for entry in visible)
    assert not any("SEC/CFTC" in entry.headline for entry in visible)


def test_timeline_includes_same_day_entry(timeline):
    headlines = [entry.headline for entry in timeline.visible()]
    assert any("Flash Crash" in h for h in headlines)


def test_timeline_future_lookup_raises(timeline):
    with pytest.raises(LookaheadError):
        timeline.on(date(2010, 9, 30))


def test_timeline_lookback_window_bounds_results(timeline):
    recent = timeline.visible(lookback_days=3)
    assert all((CRASH - entry.published).days <= 3 for entry in recent)

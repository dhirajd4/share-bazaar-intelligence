"""Daily OHLCV bars, from cached fixtures or live yfinance.

Every read goes through a `SimClock`. There is no unclocked accessor, because
the moment one exists someone will use it and the replay stops meaning anything.

Fixtures vs live:
  - Fixtures are cached *real* yfinance responses, committed so the repo is
    reproducible and testable offline. They are not invented numbers.
  - `--live` refetches from Yahoo. Useful for extending to a new regime;
    slower, rate-limited, and occasionally revises history underneath you,
    which is exactly why the default is the cache.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from contagion.clock import SimClock
from contagion.config import FIXTURES_DIR


@dataclass(frozen=True)
class Bar:
    """One day of OHLCV for one ticker."""

    ticker: str
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int

    @property
    def range_pct(self) -> float:
        """Intraday high-low range as a percentage of the open.

        A cheap, honest proxy for stress: on a normal SPY day this is well
        under 2%; on 2010-05-06 it is above 10%.
        """
        return (self.high - self.low) / self.open * 100.0

    @property
    def close_change_pct(self) -> float:
        """Open-to-close move, in percent."""
        return (self.close - self.open) / self.open * 100.0

    def describe(self) -> str:
        """A compact, human- and model-readable one-line summary."""
        return (
            f"{self.ticker} {self.day.isoformat()}: "
            f"open {self.open:.2f}, high {self.high:.2f}, low {self.low:.2f}, "
            f"close {self.close:.2f} ({self.close_change_pct:+.2f}%), "
            f"intraday range {self.range_pct:.2f}%, volume {self.volume:,}"
        )


class MarketData:
    """Point-in-time-safe access to daily bars.

    Construct with a clock; every lookup is checked against it.
    """

    def __init__(self, clock: SimClock, bars: dict[str, list[Bar]]) -> None:
        self._clock = clock
        self._bars = {
            ticker: sorted(series, key=lambda b: b.day)
            for ticker, series in bars.items()
        }

    @classmethod
    def from_fixture(cls, clock: SimClock, name: str = "spy_2010_flash_crash") -> "MarketData":
        """Load a committed fixture of real, previously-fetched yfinance data."""
        path = Path(FIXTURES_DIR) / f"{name}.json"
        if not path.exists():
            available = sorted(p.stem for p in Path(FIXTURES_DIR).glob("*.json"))
            raise FileNotFoundError(
                f"no fixture {name!r} at {path}. Available: {available or 'none'}"
            )
        payload = json.loads(path.read_text())
        bars: dict[str, list[Bar]] = {}
        for ticker, rows in payload["bars"].items():
            bars[ticker] = [
                Bar(
                    ticker=ticker,
                    day=date.fromisoformat(row["date"]),
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                )
                for row in rows
            ]
        return cls(clock, bars)

    @classmethod
    def from_yfinance(
        cls,
        clock: SimClock,
        tickers: list[str],
        start: date,
        end: date,
    ) -> "MarketData":
        """Fetch live from Yahoo Finance. Slower, and history can be revised."""
        import yfinance as yf  # imported lazily; the offline path shouldn't pay for it

        bars: dict[str, list[Bar]] = {}
        for ticker in tickers:
            frame = yf.Ticker(ticker).history(
                start=start.isoformat(), end=end.isoformat(), auto_adjust=False
            )
            bars[ticker] = [
                Bar(
                    ticker=ticker,
                    day=index.date(),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=int(row["Volume"]),
                )
                for index, row in frame.iterrows()
            ]
        return cls(clock, bars)

    def bar_on(self, ticker: str, day: date) -> Bar:
        """The bar for `day`, refusing to return one from the simulated future."""
        self._clock.assert_visible(day, what=f"{ticker} bar for {day.isoformat()}")
        for bar in self._bars.get(ticker, []):
            if bar.day == day:
                return bar
        raise KeyError(f"no {ticker} bar for {day.isoformat()} (market holiday, or outside fixture range)")

    def latest(self, ticker: str) -> Bar:
        """The most recent visible bar at the current simulated instant."""
        visible = self.history(ticker)
        if not visible:
            raise KeyError(
                f"no visible {ticker} bars at {self._clock.now().isoformat()}"
            )
        return visible[-1]

    def history(self, ticker: str, lookback: int | None = None) -> list[Bar]:
        """All visible bars for `ticker`, oldest first, optionally the last N.

        This is the only bulk accessor, and it filters by the clock rather than
        asserting — a caller asking for "the history so far" is asking a
        legitimate question, and the honest answer is the visible prefix.
        """
        visible = [b for b in self._bars.get(ticker, []) if self._clock.is_visible(b.day)]
        return visible[-lookback:] if lookback else visible

    @property
    def tickers(self) -> list[str]:
        return sorted(self._bars)

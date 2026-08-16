"""Dated narrative context for a replayed regime.

Every entry carries a `published` date, and retrieval is filtered to entries
published on or before the simulated present. This is the whole point: the
single most seductive lookahead bug in a project like this is letting an agent
read the post-mortem of the crash it is currently trading through.

The SEC/CFTC joint report explaining the Flash Crash was published on
2010-09-30. An agent trading 2010-05-06 must not see it, and here it cannot:
`TimelineData.visible()` filters it out, and `entry_on()` raises.

In Phase 4 this module is replaced by real retrieval — chunk, embed, hybrid
search over actual Wikipedia timeline text and EDGAR filings — but the
point-in-time filter stays exactly where it is.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from contagion.clock import SimClock
from contagion.config import FIXTURES_DIR


@dataclass(frozen=True)
class TimelineEntry:
    """One dated piece of narrative context."""

    published: date
    headline: str
    body: str
    source: str

    def describe(self) -> str:
        return f"[{self.published.isoformat()}] {self.headline}\n{self.body}"


class TimelineData:
    """Point-in-time-safe access to dated narrative entries."""

    def __init__(self, clock: SimClock, entries: list[TimelineEntry]) -> None:
        self._clock = clock
        self._entries = sorted(entries, key=lambda e: e.published)

    @classmethod
    def from_fixture(cls, clock: SimClock, name: str = "timeline_2010_flash_crash") -> "TimelineData":
        path = Path(FIXTURES_DIR) / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"no timeline fixture at {path}")
        payload = json.loads(path.read_text())
        entries = [
            TimelineEntry(
                published=date.fromisoformat(row["published"]),
                headline=row["headline"],
                body=row["body"],
                source=row["source"],
            )
            for row in payload["entries"]
        ]
        return cls(clock, entries)

    def visible(self, lookback_days: int | None = None) -> list[TimelineEntry]:
        """Entries published on or before the simulated present, oldest first.

        `lookback_days` additionally bounds how far back to look, which is what
        you want for "what's the current narrative" rather than "everything
        ever written".
        """
        now = self._clock.now().date()
        entries = [e for e in self._entries if e.published <= now]
        if lookback_days is not None:
            floor = now - timedelta(days=lookback_days)
            entries = [e for e in entries if e.published >= floor]
        return entries

    def latest(self) -> TimelineEntry | None:
        """The most recent visible entry, or None if nothing is published yet."""
        visible = self.visible()
        return visible[-1] if visible else None

    def on(self, day: date) -> list[TimelineEntry]:
        """Entries published exactly on `day`, refusing future dates."""
        self._clock.assert_visible(day, what=f"timeline entries for {day.isoformat()}")
        return [e for e in self._entries if e.published == day]

    def __len__(self) -> int:
        return len(self._entries)

"""Point-in-time clock — the discipline underneath everything else.

The single rule this module exists to enforce: **no component may ever see data
timestamped after the simulated present.** A strategy that peeks at tomorrow's
close will look brilliant and mean nothing, and the bug is invisible in the
output — the PnL curve just quietly becomes fiction.

So lookahead is not a thing we try to avoid by being careful. It raises.

Two design choices are deliberate:

1. `assert_visible` raises rather than filtering. A silent filter turns a
   lookahead bug into a slightly-wrong number; an exception turns it into a
   stack trace pointing at the offending caller.
2. The clock is passed *explicitly* to anything that reads data, rather than
   living in a module global. Globals make it possible to forget the clock;
   a required parameter does not.

In Phase 3 this same check moves inside the MCP servers, so that a *malicious*
agent asking for tomorrow's price is refused by the data layer rather than
merely discouraged by a prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone


class LookaheadError(RuntimeError):
    """Raised when something tries to read data from the simulated future.

    This is always a bug — either in a data adapter that forgot to filter, or
    in an agent that constructed a query it had no business constructing.
    Never catch this to "keep going"; the run is compromised once it fires.
    """


def _as_utc(value: date | datetime) -> datetime:
    """Coerce a date or naive/aware datetime to an aware UTC datetime.

    A bare `date` becomes midnight UTC. Comparing a naive datetime to an aware
    one raises TypeError in Python, and that failure would show up deep inside
    a comparison rather than at the boundary, so we normalise on the way in.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)


@dataclass
class SimClock:
    """A clock that walks forward through a replayed historical window.

    The clock never moves backward and never runs past `end`. `now()` is the
    simulated present: the boundary between what is knowable and what is not.
    """

    start: datetime
    end: datetime
    step: timedelta

    _now: datetime | None = None

    @classmethod
    def over(
        cls,
        start: date | datetime,
        end: date | datetime,
        step: timedelta = timedelta(days=1),
    ) -> "SimClock":
        """Build a clock spanning [start, end] inclusive of the start tick."""
        start_utc, end_utc = _as_utc(start), _as_utc(end)
        if end_utc < start_utc:
            raise ValueError(f"end {end_utc} precedes start {start_utc}")
        if step <= timedelta(0):
            raise ValueError(f"step must be positive, got {step}")
        return cls(start=start_utc, end=end_utc, step=step)

    def now(self) -> datetime:
        """The simulated present. Data at or before this instant is visible."""
        return self._now if self._now is not None else self.start

    @property
    def exhausted(self) -> bool:
        """True once the clock has reached the end of the replay window."""
        return self.now() >= self.end

    def advance(self) -> datetime:
        """Move one step forward, clamped at `end`. Returns the new present."""
        if self.exhausted:
            raise LookaheadError(
                f"clock already at end of replay window ({self.end.isoformat()}); "
                "advancing further would leave the replayed data"
            )
        self._now = min(self.now() + self.step, self.end)
        return self._now

    def ticks(self):
        """Iterate the simulated present from start to end inclusive.

        Yields the current instant *before* advancing, so the first value is
        `start` and the last is `end`.
        """
        yield self.now()
        while not self.exhausted:
            yield self.advance()

    def is_visible(self, timestamp: date | datetime) -> bool:
        """True if data stamped `timestamp` may be read at the current instant."""
        return _as_utc(timestamp) <= self.now()

    def assert_visible(self, timestamp: date | datetime, what: str = "data") -> None:
        """Raise LookaheadError if `timestamp` is in the simulated future.

        `what` should name the thing being read ("SPY close 2010-05-07",
        "8-K filed 2010-05-10") so the traceback is self-explanatory.
        """
        if not self.is_visible(timestamp):
            stamp = _as_utc(timestamp)
            raise LookaheadError(
                f"lookahead: {what} is dated {stamp.isoformat()}, "
                f"but the simulated present is {self.now().isoformat()}. "
                "Nothing may read data from the future."
            )

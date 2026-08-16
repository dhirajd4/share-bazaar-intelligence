"""M0 — "One day, one headline, one call".

The smallest thing that is genuinely part of Contagion rather than a toy: a
single structured LLM call reads one simulated day's OHLCV plus whatever
narrative context was *published by then*, and returns a validated `DayRead`.

No agent loop. No tools. No order book. Those are M1 and later. What M0 pins
down is the contract everything else will be built on:

  - the clock decides what is knowable
  - the data layer refuses to serve the future
  - the model's output is schema-constrained, not parsed out of prose
  - the reasoning is auditable against the input

Done when: every output validates against the JSON schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from contagion.clock import SimClock
from contagion.data.market import Bar, MarketData
from contagion.data.timeline import TimelineData
from contagion.llm.client import LLMClient
from contagion.llm.schemas import DayRead, Sentiment, Side

SYSTEM_PROMPT = """\
You are a discretionary trader reading a single session of market data during a \
historical replay.

You are seeing this day as it happened, with no knowledge of what came after. \
Reason only from the data provided. Do not use anything you may recall about \
this date from training — if you find yourself reaching for hindsight about how \
this episode resolved, that is exactly the reasoning to discard. The value of \
this exercise depends entirely on you not doing it.

Judge the session on its own terms:
- A wide intraday range on heavy volume is evidence of stress, whatever the close.
- A large gap between the low and the close means the move was rejected; that is \
information about liquidity, not just direction.
- Absence of news is itself a signal. A violent move with no narrative behind it \
is more likely to be mechanical than fundamental.

Every item in `evidence` must be checkable against the data you were given — \
quote the actual figures. Do not pad the list; two precise items beat five vague \
ones. Keep `reasoning` to two or three sentences of plain prose, no preamble.

Size honestly. `flat` with size 0 is a legitimate and often correct answer; \
committing capital to a session you cannot explain is not.\
"""


@dataclass
class M0Result:
    """One M0 run: what was asked, what came back, and whether it held up."""

    day: date
    bar: Bar
    read: DayRead
    prompt: str
    coherent: bool
    coherence_error: str | None

    def describe(self) -> str:
        lines = [
            f"=== M0: {self.bar.ticker} on {self.day.isoformat()} ===",
            "",
            self.bar.describe(),
            "",
            f"  sentiment    {self.read.sentiment.value}  (confidence {self.read.confidence:.2f})",
            f"  position     {self.read.side.value}, {self.read.size_pct:.0f}% of book",
            f"  stress       {self.read.stress_score:.2f}",
            "",
            f"  {self.read.reasoning}",
            "",
            "  evidence:",
        ]
        lines.extend(f"    - {item}" for item in self.read.evidence)
        if not self.coherent:
            lines += ["", f"  !! incoherent output: {self.coherence_error}"]
        return "\n".join(lines)


def build_prompt(
    market: MarketData,
    timeline: TimelineData,
    ticker: str,
    day: date,
    lookback: int = 5,
) -> str:
    """Assemble the user turn for one simulated day.

    Everything here is clock-filtered before it reaches the string. That is the
    load-bearing detail: the prompt physically cannot contain future data,
    rather than merely being instructed not to use it. Prompts are advice;
    the data layer is enforcement.
    """
    bar = market.bar_on(ticker, day)
    history = [b for b in market.history(ticker, lookback=lookback + 1) if b.day < day]
    news = timeline.visible(lookback_days=30)

    parts = [
        f"Simulated date: {day.isoformat()}",
        "",
        "TODAY'S SESSION",
        bar.describe(),
        "",
    ]

    if history:
        parts.append(f"PRECEDING {len(history)} SESSIONS (oldest first)")
        parts.extend(b.describe() for b in history)
    else:
        parts.append("PRECEDING SESSIONS: none available in this replay window.")
    parts.append("")

    if news:
        parts.append("NARRATIVE CONTEXT PUBLISHED ON OR BEFORE TODAY")
        parts.extend(entry.describe() for entry in news)
    else:
        parts.append("NARRATIVE CONTEXT: nothing published in the last 30 days.")
    parts += [
        "",
        "Give your structured read of this session.",
    ]
    return "\n".join(parts)


def run(
    *,
    day: date,
    ticker: str = "SPY",
    lookback: int = 5,
    llm: LLMClient | None = None,
    offline: bool = False,
) -> M0Result:
    """Run milestone M0 for one simulated day.

    With `offline=True` the prompt is built and the data layer fully exercised,
    but the model call is replaced by a deterministic stub — so the pipeline is
    testable, and explorable, without a credential.
    """
    # The clock's present is the day being read: today's completed session is
    # visible, tomorrow's is not.
    clock = SimClock.over(start=day - timedelta(days=90), end=day)
    while clock.now().date() < day:
        clock.advance()

    market = MarketData.from_fixture(clock)
    timeline = TimelineData.from_fixture(clock)
    prompt = build_prompt(market, timeline, ticker, day, lookback=lookback)
    bar = market.bar_on(ticker, day)

    if offline:
        read = _offline_read(bar)
    else:
        read = (llm or LLMClient()).parse(
            schema=DayRead, system=SYSTEM_PROMPT, user=prompt
        )

    coherent, error = read.is_coherent()
    return M0Result(
        day=day,
        bar=bar,
        read=read,
        prompt=prompt,
        coherent=coherent,
        coherence_error=error,
    )


def _offline_read(bar: Bar) -> DayRead:
    """A deterministic stand-in for the model, for offline runs and tests.

    Crude on purpose. It is a plumbing check, not a strategy — its only job is
    to prove the pipeline produces a schema-valid object end to end. Do not
    read anything into its numbers.
    """
    stress = min(bar.range_pct / 12.0, 1.0)
    if bar.close_change_pct < -1.0:
        sentiment, side = Sentiment.BEARISH, Side.SHORT
    elif bar.close_change_pct > 1.0:
        sentiment, side = Sentiment.BULLISH, Side.LONG
    else:
        sentiment, side = Sentiment.NEUTRAL, Side.FLAT

    return DayRead(
        sentiment=sentiment,
        confidence=0.5,
        side=side,
        size_pct=0.0 if side is Side.FLAT else 10.0,
        stress_score=round(stress, 3),
        reasoning=(
            "Offline stub: mechanical read from the day's open-to-close move and "
            "intraday range. No model was called."
        ),
        evidence=[
            f"open-to-close {bar.close_change_pct:+.2f}%",
            f"intraday range {bar.range_pct:.2f}% of open",
            f"volume {bar.volume:,}",
        ],
    )

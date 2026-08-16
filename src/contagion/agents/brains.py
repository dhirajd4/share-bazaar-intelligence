"""Two brains, one contract.

`RuleBrain` is deterministic and needs no credential. `LLMBrain` calls the model.
Both return a `DayRead`, so an agent cannot tell which it is talking to — which
is what makes "flip to live with no code change" true rather than aspirational.

Keeping the deterministic one permanently (not as scaffolding to delete later)
earns its place three times over:

- **It's the control.** Phase 7 tournaments need a non-LLM baseline. An LLM
  archetype that can't beat a five-line momentum rule has not demonstrated
  anything, and without the baseline in the bracket you'd never know.
- **It makes tests fast and free.** The whole suite runs in under a second.
- **It isolates blame.** When a replay misbehaves, running it with `RuleBrain`
  answers "is this the harness or the model?" in one command.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contagion.agents.base import Observation
from contagion.llm.client import LLMClient
from contagion.llm.schemas import DayRead, Sentiment, Side

SYSTEM_PROMPT = """\
You are a momentum trader in a historical market replay, trading one instrument.

You are seeing this session as it happened, with no knowledge of what came \
after. Reason only from the data provided. Do not use anything you may recall \
about this date from training — if you find yourself reaching for hindsight \
about how this episode resolved, that is exactly the reasoning to discard.

Your mandate is momentum: you trade continuation, not reversal. You are not \
trying to call tops or bottoms. If recent sessions trend up you lean long; if \
they trend down you lean short; if there is no trend you stand aside.

Two things that matter more than direction:
- A wide intraday range on heavy volume means the trend is not clean, whatever \
its direction. Size down when the tape is disorderly.
- A large gap between the session's low and its close means the move was \
rejected. That is information about liquidity, and it argues against chasing.

Every item in `evidence` must be checkable against the data you were given — \
quote the actual figures. Keep `reasoning` to two or three sentences of plain \
prose, no preamble.

`flat` with size 0 is a legitimate and often correct answer. You are not \
required to have a position.\
"""


@dataclass
class RuleBrain:
    """A deterministic momentum rule. The control arm, not a placeholder.

    Signal: sign of the N-session return, gated on trend cleanliness. Crude by
    design — it exists to be beaten, and to be a fixed reference point when
    something else changes.
    """

    lookback: int = 3
    threshold_pct: float = 0.5
    name: str = "rule:momentum"

    def read(self, observation: Observation) -> DayRead:
        history = observation.history
        bar = observation.bar

        # Trend over the lookback window, measured close-to-close.
        if len(history) >= self.lookback:
            past = history[-self.lookback].close
            trend_pct = (bar.close - past) / past * 100.0
        else:
            trend_pct = bar.close_change_pct

        # Disorderly tape: wide range relative to a normal session.
        stress = min(bar.range_pct / 12.0, 1.0)
        disorderly = bar.range_pct > 4.0

        if trend_pct > self.threshold_pct and not disorderly:
            sentiment, side = Sentiment.BULLISH, Side.LONG
        elif trend_pct < -self.threshold_pct and not disorderly:
            sentiment, side = Sentiment.BEARISH, Side.SHORT
        elif disorderly:
            # Trend exists but the tape is a mess — stand aside rather than chase.
            sentiment = (
                Sentiment.BEARISH if trend_pct < 0 else Sentiment.BULLISH
            )
            side = Side.FLAT
        else:
            sentiment, side = Sentiment.NEUTRAL, Side.FLAT

        # Confidence scales with trend strength, discounted by disorder.
        confidence = min(abs(trend_pct) / 5.0, 1.0) * (1.0 - stress * 0.5)
        size = 0.0 if side is Side.FLAT else round(min(abs(trend_pct) * 8, 40.0), 1)

        return DayRead(
            sentiment=sentiment,
            confidence=round(max(confidence, 0.0), 3),
            side=side,
            size_pct=size,
            stress_score=round(stress, 3),
            reasoning=(
                f"{self.lookback}-session return {trend_pct:+.2f}%, intraday range "
                f"{bar.range_pct:.2f}%. "
                + (
                    "Tape is disorderly, so standing aside despite the trend."
                    if disorderly
                    else "Trend is clean enough to follow."
                )
            ),
            evidence=[
                f"{self.lookback}-session close-to-close {trend_pct:+.2f}%",
                f"today's range {bar.range_pct:.2f}% of open",
                f"volume {bar.volume:,}",
            ],
        )


@dataclass
class LLMBrain:
    """Calls the model for a structured read. Needs a credential.

    Note it reuses M0's `DayRead` schema and `LLMClient` unchanged — M0's output
    contract becomes M1's decision input, which is the payoff for having built
    the seam in Phase 1 rather than inlining the API call.
    """

    client: LLMClient = field(default_factory=LLMClient)
    name: str = "llm:momentum"

    def read(self, observation: Observation) -> DayRead:
        return self.client.parse(
            schema=DayRead,
            system=SYSTEM_PROMPT,
            user=observation.describe() + "\n\nGive your structured read of this session.",
        )

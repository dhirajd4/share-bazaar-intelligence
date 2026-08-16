"""Structured output schemas.

These are Pydantic models, and they do double duty: they are the JSON Schema the
API is *constrained* to produce, and the runtime validator on the way back in.
That combination is what makes M0's success criterion ("every output validates
against a JSON schema") a property of the system rather than a hope.

A note on schema design, because it matters more than it looks:

  Every field here is one the *simulation* needs. `reasoning` and `evidence`
  exist so a human (and, from Phase 7, the Integrity Judge) can audit *why* a
  position was taken, not just what it was. An agent that says "short, 80% of
  book" and cannot point at the bar or headline that justifies it is exactly
  the failure mode the whole project is built to catch.

Constraint support is partial — `ge`/`le` bounds are enforced client-side by the
SDK rather than by the constrained decoder, so they still raise on violation but
do not shape generation. Enums and required fields *are* enforced server-side.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Sentiment(str, Enum):
    """How the agent reads the tape."""

    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class Side(str, Enum):
    """Direction of the suggested position.

    FLAT is a first-class answer, not a failure to decide. An agent that is
    always in the market is an agent that has confused activity with edge.
    """

    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class DayRead(BaseModel):
    """One agent's structured read of a single simulated trading day.

    This is milestone M0's entire output contract: no order book, no loop, no
    tools — one call in, one validated object out.
    """

    sentiment: Sentiment = Field(
        description="Overall read of the session from the price action and any visible news."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="How strongly the visible evidence supports this read, 0.0 to 1.0.",
    )
    side: Side = Field(
        description="Suggested position for the next session: long, short, or flat."
    )
    size_pct: float = Field(
        ge=0.0,
        le=100.0,
        description=(
            "Percentage of available capital to commit, 0 to 100. "
            "Must be 0 when side is 'flat'."
        ),
    )
    stress_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How dislocated the market looks, 0.0 (orderly) to 1.0 (liquidity "
            "has broken down). Judged from the intraday range, volume, and "
            "gap behaviour — not from knowing what happened next."
        ),
    )
    reasoning: str = Field(
        description="Two or three sentences explaining the read. Plain prose, no preamble."
    )
    evidence: list[str] = Field(
        description=(
            "Specific facts from the supplied data that justify the read — quote "
            "figures and headlines. Each item must be checkable against the input."
        )
    )

    def is_coherent(self) -> tuple[bool, str | None]:
        """Cheap internal-consistency check the schema itself cannot express.

        JSON Schema can constrain each field independently but not the relation
        *between* fields, so a decoder-valid object can still be nonsense. This
        is the seam where Phase 7's Integrity Judge will eventually live; for
        now it catches the two contradictions that actually show up.
        """
        if self.side is Side.FLAT and self.size_pct != 0:
            return False, f"side is flat but size_pct is {self.size_pct}, expected 0"
        if self.side is not Side.FLAT and self.size_pct == 0:
            return False, f"side is {self.side.value} but size_pct is 0, which is flat"
        return True, None

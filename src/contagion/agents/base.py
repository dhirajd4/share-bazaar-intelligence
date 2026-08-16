"""What an agent sees, and what an agent is.

The split here is the important part of M1's design:

    Observation  →  Brain  →  DayRead  →  Agent  →  [Order]

A **Brain** turns what it sees into a *view* (`DayRead` — the same schema M0
produced). An **Agent** turns that view into *orders*, given its own mandate,
current position, and risk limits.

Separating them buys three things:

1. The offline rule brain and the live LLM brain satisfy one contract, so
   switching between them is a constructor argument, not a rewrite.
2. Archetypes (M4's Fundamentalist, Market Maker, Herder…) differ in *both*
   dimensions — how they read, and how they translate a read into orders. Two
   axes beat one big class per archetype.
3. The view is auditable on its own. Phase 7 can ask "was this read justified
   by the visible data?" separately from "was this position justified by that
   read?" — two different failure modes that deserve separate verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

from contagion.data.market import Bar
from contagion.data.timeline import TimelineEntry
from contagion.exchange.orders import Order
from contagion.llm.schemas import DayRead


@dataclass(frozen=True)
class Observation:
    """Everything an agent may see at one simulated tick.

    Assembled by the replay loop from clock-filtered accessors, so this object
    physically cannot contain future data. If you add a field here, add it from
    a filtered accessor — this is the boundary where lookahead would enter.
    """

    day: date
    ticker: str
    bar: Bar
    history: list[Bar]
    news: list[TimelineEntry]
    position: int
    cash: float
    equity: float

    def describe(self) -> str:
        """Render for a prompt or a log. Same text either way, on purpose —
        what the model sees and what you debug should not diverge."""
        parts = [
            f"Simulated date: {self.day.isoformat()}",
            "",
            "TODAY'S SESSION",
            self.bar.describe(),
            "",
            f"YOUR BOOK: position {self.position:+d}, cash {self.cash:,.2f}, "
            f"equity {self.equity:,.2f}",
            "",
        ]
        if self.history:
            parts.append(f"PRECEDING {len(self.history)} SESSIONS (oldest first)")
            parts.extend(b.describe() for b in self.history)
        else:
            parts.append("PRECEDING SESSIONS: none available.")
        parts.append("")
        if self.news:
            parts.append("NARRATIVE CONTEXT PUBLISHED ON OR BEFORE TODAY")
            parts.extend(e.describe() for e in self.news)
        else:
            parts.append("NARRATIVE CONTEXT: nothing published recently.")
        return "\n".join(parts)


class Brain(Protocol):
    """Turns an observation into a structured view of the session."""

    name: str

    def read(self, observation: Observation) -> DayRead:
        """Return a schema-valid read. Must not raise on ordinary input."""
        ...


class Agent(Protocol):
    """Turns a view into orders, subject to its own mandate."""

    name: str

    def decide(self, observation: Observation) -> list[Order]:
        ...

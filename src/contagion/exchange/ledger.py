"""Per-agent simulated ledger: cash, position, and PnL.

This is the "simulated ledger" the project's hard boundary refers to. Every
trade Contagion will ever make is a row in here. There is no broker, no
credential, and no code path from this module to a real venue.

Accounting is weighted-average-cost, which is enough to split PnL into realized
and unrealized without pretending to be a tax lot engine. Shorts are supported
(negative position); flipping through zero closes the old side and opens the
new one at the fill price.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contagion.exchange.orders import Fill, OrderSide


@dataclass
class Ledger:
    """One agent's book.

    Invariant worth holding onto:

        equity == cash + position * mark
        equity - initial_cash == realized_pnl + unrealized_pnl(mark)

    A test asserts it, because an accounting bug here silently corrupts every
    leaderboard number downstream.
    """

    agent: str
    initial_cash: float = 1_000_000.0
    cash: float = field(init=False)
    position: int = 0
    avg_price: float = 0.0
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    fills: list[Fill] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cash = self.initial_cash

    def apply(self, fill: Fill) -> None:
        """Book a fill: move cash, update the position, realize PnL if reducing."""
        signed = fill.side.sign * fill.quantity

        self.cash -= signed * fill.price
        self.cash -= fill.fee
        self.fees_paid += fill.fee
        self.realized_pnl -= fill.fee

        old, new = self.position, self.position + signed

        opening_or_adding = old == 0 or (old > 0) == (signed > 0)
        if opening_or_adding:
            total_cost = abs(old) * self.avg_price + abs(signed) * fill.price
            self.avg_price = total_cost / abs(new) if new != 0 else 0.0
        else:
            # Reducing, closing, or flipping: realize on the closed portion.
            closed = min(abs(old), abs(signed))
            if old > 0:
                self.realized_pnl += closed * (fill.price - self.avg_price)
            else:
                self.realized_pnl += closed * (self.avg_price - fill.price)

            if new == 0:
                self.avg_price = 0.0
            elif (new > 0) != (old > 0):
                # Flipped through zero — the remainder is a new position.
                self.avg_price = fill.price
            # Partial reduction leaves avg_price untouched, by definition.

        self.position = new
        self.fills.append(fill)

    def unrealized_pnl(self, mark: float) -> float:
        """Open-position PnL at `mark`. Zero when flat."""
        if self.position == 0:
            return 0.0
        return self.position * (mark - self.avg_price)

    def equity(self, mark: float) -> float:
        """Cash plus the marked value of the open position."""
        return self.cash + self.position * mark

    def total_pnl(self, mark: float) -> float:
        return self.equity(mark) - self.initial_cash

    def return_pct(self, mark: float) -> float:
        return self.total_pnl(mark) / self.initial_cash * 100.0

    @property
    def turnover(self) -> float:
        """Total notional traded. High turnover with flat PnL is a smell.

        Specifically it's the smell the Integrity Judge hunts in Phase 7:
        volume without net position change is what wash trading looks like.
        """
        return sum(f.notional for f in self.fills)

    def describe(self, mark: float) -> str:
        return (
            f"{self.agent}: equity {self.equity(mark):,.2f} "
            f"({self.return_pct(mark):+.2f}%), position {self.position:+d} "
            f"@ avg {self.avg_price:.2f}, realized {self.realized_pnl:+,.2f}, "
            f"unrealized {self.unrealized_pnl(mark):+,.2f}, "
            f"fees {self.fees_paid:,.2f}, {len(self.fills)} fills"
        )

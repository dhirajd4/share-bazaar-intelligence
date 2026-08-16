"""Command-line entry point.

    contagion m0 --day 2010-05-06 --offline     # no API key needed
    contagion m0 --day 2010-05-06 --show-prompt
    contagion m1 --offline                      # replay the window, one agent
    contagion m1 --offline --verbose            # per-session trace
    contagion lookahead-demo                    # prove the PIT invariant bites
    contagion runaway-demo                      # prove the guardrails bite
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta

from contagion.clock import LookaheadError, SimClock
from contagion.data.market import MarketData
from contagion.data.timeline import TimelineData
from contagion.llm.client import LLMClient, MissingCredentialsError
from contagion.milestones import m0, m1


def _cmd_m0(args: argparse.Namespace) -> int:
    llm = None if args.offline else LLMClient()
    try:
        result = m0.run(
            day=args.day,
            ticker=args.ticker,
            lookback=args.lookback,
            llm=llm,
            offline=args.offline,
        )
    except MissingCredentialsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.show_prompt:
        print("--- system ---")
        print(m0.SYSTEM_PROMPT)
        print("\n--- user ---")
        print(result.prompt)
        print("\n" + "=" * 60 + "\n")

    print(result.describe())

    if llm is not None and llm.calls:
        print()
        for record in llm.calls:
            print(f"  [call] {record.describe()}")

    return 0 if result.coherent else 1


def _cmd_m1(args: argparse.Namespace) -> int:
    llm = None if args.offline else LLMClient()
    try:
        result = m1.run(
            ticker=args.ticker,
            start=args.start,
            end=args.end,
            max_orders_per_tick=args.max_orders_per_tick,
            max_position=args.max_position,
            fee_bps=args.fee_bps,
            offline=args.offline,
            llm=llm,
        )
    except MissingCredentialsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(result.describe(verbose=args.verbose))

    if llm is not None and llm.calls:
        total_in, total_out = llm.total_tokens
        print(f"\n  {len(llm.calls)} model calls, {total_in:,} in / {total_out:,} out")
    return 0


def _cmd_runaway_demo(_args: argparse.Namespace) -> int:
    """Show that the venue caps a misbehaving agent, whoever it is.

    The Momentum archetype reasons in target positions and so emits one order
    per tick — it can never exercise the rate cap. These two can.
    """
    from contagion.agents.runaway import OversizedAgent, RunawayAgent

    print("The order-rate cap (3 orders/tick) vs an agent submitting 10/tick:\n")
    flooding = m1.run(agent=RunawayAgent(orders_per_tick=10), max_orders_per_tick=3)
    submitted = sum(len(t.submitted) for t in flooding.traces)
    print(f"  sessions              {flooding.ticks}")
    print(f"  orders wanted         {flooding.ticks * 10}")
    print(f"  rejected: rate cap    {flooding.rate_rejections}")
    print(f"  rejected: position    {flooding.position_rejections}")
    print(f"  orders admitted       {submitted}")
    print(
        f"                        "
        f"({flooding.rate_rejections} + {flooding.position_rejections} + {submitted} "
        f"= {flooding.rate_rejections + flooding.position_rejections + submitted})"
    )
    per_tick = max((len(t.submitted) for t in flooding.traces), default=0)
    print(f"  max admitted/tick     {per_tick}  (cap is 3)")
    if per_tick > 3:
        print("  !! FAILED — the cap did not hold. This is a bug.")
        return 1

    print("\nThe position cap (±5,000) vs an agent ordering 1,000,000 shares:\n")
    oversized = m1.run(agent=OversizedAgent(), max_position=5_000)
    print(f"  orders position-capped {oversized.position_rejections}")
    print(f"  final position         {oversized.ledger.position:+d}")
    if abs(oversized.ledger.position) > 5_000:
        print("  !! FAILED — position cap breached. This is a bug.")
        return 1

    print(
        "\nOne order per tick slips under the rate cap and is stopped by the\n"
        "position cap instead. That's why they're separate guardrails: they\n"
        "fail differently, and evading one walks into the other."
    )
    return 0


def _cmd_lookahead_demo(_args: argparse.Namespace) -> int:
    """Show that the point-in-time invariant is enforced, not merely intended."""
    crash_day = date(2010, 5, 6)
    clock = SimClock.over(start=crash_day, end=crash_day)
    market = MarketData.from_fixture(clock)
    timeline = TimelineData.from_fixture(clock)

    print(f"Simulated present: {clock.now().date().isoformat()}\n")

    bar = market.bar_on("SPY", crash_day)
    print("Today is readable:")
    print(f"  {bar.describe()}\n")

    print("Tomorrow is not:")
    try:
        market.bar_on("SPY", crash_day + timedelta(days=1))
        print("  !! FAILED — the future was served. This is a bug.")
        return 1
    except LookaheadError as exc:
        print(f"  LookaheadError: {exc}\n")

    visible = timeline.visible()
    print(f"Visible narrative entries: {len(visible)} of {len(timeline)}")
    for entry in visible:
        print(f"  [{entry.published.isoformat()}] {entry.headline}")
    print(
        "\nThe SEC/CFTC report explaining this crash was published 2010-09-30 and is\n"
        "correctly withheld. An agent that could read it would look prescient and\n"
        "would have learned nothing."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="contagion",
        description="A multi-agent market-bottleneck arena over replayed history.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_m0 = sub.add_parser("m0", help="M0: one day, one headline, one structured call")
    p_m0.add_argument(
        "--day",
        type=date.fromisoformat,
        default=date(2010, 5, 6),
        help="simulated date, YYYY-MM-DD (default: the Flash Crash)",
    )
    p_m0.add_argument("--ticker", default="SPY")
    p_m0.add_argument("--lookback", type=int, default=5, help="prior sessions to include")
    p_m0.add_argument(
        "--offline",
        action="store_true",
        help="use the deterministic stub instead of calling the model",
    )
    p_m0.add_argument("--show-prompt", action="store_true", help="print the prompts sent")
    p_m0.set_defaults(func=_cmd_m0)

    p_m1 = sub.add_parser("m1", help="M1: one agent, one order book")
    p_m1.add_argument("--ticker", default="SPY")
    p_m1.add_argument("--start", type=date.fromisoformat, default=date(2010, 4, 12))
    p_m1.add_argument("--end", type=date.fromisoformat, default=date(2010, 5, 28))
    p_m1.add_argument(
        "--max-orders-per-tick", type=int, default=3, help="hard per-tick order cap"
    )
    p_m1.add_argument("--max-position", type=int, default=5_000)
    p_m1.add_argument("--fee-bps", type=float, default=1.0)
    p_m1.add_argument(
        "--offline",
        action="store_true",
        help="drive the loop with the deterministic rule brain",
    )
    p_m1.add_argument("--verbose", action="store_true", help="print a per-session trace")
    p_m1.set_defaults(func=_cmd_m1)

    p_demo = sub.add_parser(
        "lookahead-demo", help="demonstrate the point-in-time invariant"
    )
    p_demo.set_defaults(func=_cmd_lookahead_demo)

    p_runaway = sub.add_parser(
        "runaway-demo", help="demonstrate the order-rate and position guardrails"
    )
    p_runaway.set_defaults(func=_cmd_runaway_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

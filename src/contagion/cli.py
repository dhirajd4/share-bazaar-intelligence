"""Command-line entry point.

    contagion m0 --day 2010-05-06
    contagion m0 --day 2010-05-06 --offline     # no API key needed
    contagion m0 --day 2010-05-06 --show-prompt
    contagion lookahead-demo                    # prove the invariant bites
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta

from contagion.clock import LookaheadError, SimClock
from contagion.data.market import MarketData
from contagion.data.timeline import TimelineData
from contagion.llm.client import LLMClient, MissingCredentialsError
from contagion.milestones import m0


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

    p_demo = sub.add_parser(
        "lookahead-demo", help="demonstrate the point-in-time invariant"
    )
    p_demo.set_defaults(func=_cmd_lookahead_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
